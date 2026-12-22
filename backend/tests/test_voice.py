import types

import httpx
import openai
import pytest
from limits import parse_many

import voice

WEBM = b"\x1a\x45\xdf\xa3" + b"\0" * 200


class FakeWhisper:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result, error, []
        self.audio = types.SimpleNamespace(transcriptions=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.result


def _segment(text, no_speech=0.01, logprob=-0.2):
    return types.SimpleNamespace(text=text, no_speech_prob=no_speech, avg_logprob=logprob)


def _result(*segments):
    return types.SimpleNamespace(text="".join(s.text for s in segments), segments=list(segments))


def _groq_error(cls, status, headers=None):
    response = httpx.Response(status, headers=headers, request=httpx.Request("POST", "https://api.groq.com"))
    return cls("secret provider detail", response=response, body=None)


@pytest.fixture()
def whisper(monkeypatch, app_module):
    app_module.limiter.reset()
    fake = FakeWhisper(_result(_segment(" What was"), _segment(" the revenue?")))
    monkeypatch.setattr(voice, "_client", lambda: fake)
    yield fake
    app_module.limiter.reset()


def _post(client, headers, data=WEBM):
    return client.post("/api/transcribe", headers=headers, files={"file": ("clip", data, "audio/webm")})


def test_returns_text_without_charging_tokens(client, session, whisper):
    r = _post(client, session)
    assert r.status_code == 200, r.text
    assert r.json() == {"text": "What was the revenue?"}
    assert whisper.calls[0]["file"] == ("voice.webm", WEBM, "audio/webm")
    assert client.get("/api/usage", headers=session).json()["tokens_used"] == 0


@pytest.mark.parametrize("head, name", [(b"\0\0\0\x20ftypisom", "voice.mp4"), (b"OggS", "voice.ogg")])
def test_safari_and_ogg_recordings(client, session, whisper, head, name):
    assert _post(client, session, head + b"\0" * 50).status_code == 200
    assert whisper.calls[0]["file"][0] == name


def test_silence_gives_empty_text(client, session, whisper):
    whisper.result = _result(_segment(" Thank you.", no_speech=0.9, logprob=-1.4))
    assert _post(client, session).json() == {"text": ""}


def test_requires_session(client, whisper):
    assert _post(client, {}).status_code == 401
    assert whisper.calls == []


def test_bad_recordings_never_reach_groq_or_use_allowance(client, session, whisper, monkeypatch):
    monkeypatch.setattr(voice, "_DEVICE_LIMITS", parse_many("1/day"))
    assert _post(client, session, b"not audio at all").status_code == 415
    assert _post(client, session, WEBM + b"\0" * voice.MAX_AUDIO_BYTES).status_code == 413
    assert whisper.calls == []
    assert _post(client, session).status_code == 200


def test_device_limit_stops_voice_only(client, session, whisper, monkeypatch):
    monkeypatch.setattr(voice, "_DEVICE_LIMITS", parse_many("1/day"))
    assert _post(client, session).status_code == 200
    r = _post(client, session)
    assert r.status_code == 429
    assert "still type" in r.json()["detail"] and "hours" in r.json()["detail"]
    assert int(r.headers["Retry-After"]) > 3600
    assert len(whisper.calls) == 1
    chat = client.post("/api/chat", headers=session, json={"message": "hi", "model_id": "openai/gpt-oss-20b"})
    assert chat.status_code == 200


def test_app_limit_is_shared_between_devices(client, session, whisper, monkeypatch):
    monkeypatch.setattr(voice, "_APP_LIMITS", parse_many("1/day"))
    assert _post(client, session).status_code == 200
    other = client.post("/api/session").json()
    r = _post(client, {"X-Device-Id": other["device_id"], "X-Device-Token": other["device_token"]})
    assert r.status_code == 429
    assert "app's free voice allowance" in r.json()["detail"]


def test_default_limits_fit_groq_free_plan():
    per = {limit.get_expiry(): limit.amount for limit in voice._APP_LIMITS}
    assert per[60] <= 10 and per[86400] <= 100
    assert per[3600] * voice.MAX_SECONDS <= 1800 and per[86400] * voice.MAX_SECONDS <= 7200


def test_groq_limit_is_passed_on_clearly(client, session, whisper):
    whisper.error = _groq_error(openai.RateLimitError, 429, {"retry-after": "600"})
    r = _post(client, session)
    assert r.status_code == 429
    assert r.headers["Retry-After"] == "600"
    assert "10 minutes" in r.json()["detail"] and "secret" not in r.text


@pytest.mark.parametrize("cls, upstream, ours", [(openai.BadRequestError, 400, 400), (openai.AuthenticationError, 401, 502)])
def test_other_groq_errors(client, session, whisper, cls, upstream, ours):
    whisper.error = _groq_error(cls, upstream)
    r = _post(client, session)
    assert r.status_code == ours
    assert "still type" in r.json()["detail"] and "secret" not in r.text


def test_can_be_turned_off(client, session, whisper, monkeypatch):
    assert client.get("/api/models").json()["voice_max_seconds"] == voice.MAX_SECONDS
    monkeypatch.setattr(voice, "VOICE_MODEL", "")
    assert client.get("/api/models").json()["voice_max_seconds"] is None
    assert _post(client, session).status_code == 404
