import asyncio
import contextlib
import hashlib
import json
import logging
import os
import tempfile
import time
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Callable, List, Literal, Sequence

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", module="pydantic")

import anyio
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from llama_index.core.llms import ChatMessage, ChatResponse, MessageRole
from llama_index.core.schema import Document as LlamaDocument
from llama_index.core.schema import MetadataMode, NodeWithScore, TextNode
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

# Security settings read the environment, so import them after load_dotenv.
import compare  # noqa: E402
import db  # noqa: E402
import embeddings  # noqa: E402
import fallback  # noqa: E402
import ingest  # noqa: E402
import overview  # noqa: E402
import pdfs  # noqa: E402
import rag  # noqa: E402
import smalltalk  # noqa: E402
import store  # noqa: E402
import vision  # noqa: E402
import voice  # noqa: E402
from security import (  # noqa: E402
    DEVICE_ID_HEADER,
    DEVICE_TOKEN_HEADER,
    client_ip,
    device_rate_key,
    ip_rate_key,
    issue_device_session,
    new_request_id,
    reject_oversized_request,
    require_device,
    save_upload_with_limit,
    settings,
    validate_model,
    validate_upload_name,
)

try:  # Groq's LlamaIndex client is built on the OpenAI SDK.
    import openai
except ImportError:  # pragma: no cover
    openai = None

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("rag_api")
access_logger = logging.getLogger("rag_api.access")

limiter = Limiter(key_func=ip_rate_key, default_limits=[settings.rate_limit_default])


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI):
    # Load the embedding model at startup, not at import, and off the event loop.
    global embedder
    embedder = await run_in_threadpool(embeddings.load)
    await run_in_threadpool(store.ensure_collection, qdrant_client, qdrant_mode)
    await run_in_threadpool(recover_interrupted_uploads)
    cleanup = asyncio.create_task(_cleanup_loop())
    try:
        yield
    finally:
        cleanup.cancel()


app = FastAPI(title="Multimodal RAG Assistant API", lifespan=lifespan)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)


# ---------------------------------------------------------------------------
# Request ids and safe error responses
# ---------------------------------------------------------------------------


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request.state.request_id = new_request_id()
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        # Handled here (inside CORS) so the browser can still read the error.
        logger.exception("Unhandled error request_id=%s path=%s", request.state.request_id, request.url.path)
        response = _error(request, 500, "Something went wrong on our side. Please try again.")
    response.headers["X-Request-ID"] = request.state.request_id
    if request.url.path not in ("/health", "/ready"):
        access_logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.0f",
            request.state.request_id,
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
        )
    return response


# Added last so it is the outermost middleware and every response,
# including errors, carries the CORS headers.
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.frontend_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", DEVICE_ID_HEADER, DEVICE_TOKEN_HEADER],
    expose_headers=["X-Request-ID", "Retry-After"],
)


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or new_request_id()


def _error(request: Request, status_code: int, detail: str, headers=None) -> JSONResponse:
    request_id = _request_id(request)
    merged = {"X-Request-ID": request_id, **(headers or {})}
    return JSONResponse(
        status_code=status_code,
        content={"detail": detail, "request_id": request_id},
        headers=merged,
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return _error(request, exc.status_code, detail, getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    fields = sorted({".".join(str(p) for p in err.get("loc", ())[1:]) or "body" for err in exc.errors()})
    return _error(request, 422, f"Invalid request. Check these fields: {', '.join(fields)}.")


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    logger.info("Rate limit hit ip=%s path=%s limit=%s", client_ip(request), request.url.path, exc.detail)
    return _error(
        request,
        429,
        "You're sending requests too quickly. Please wait a moment and try again.",
        {"Retry-After": "60"},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error request_id=%s path=%s", _request_id(request), request.url.path)
    return _error(request, 500, "Something went wrong on our side. Please try again.")


_BUSY = "The model is busy right now. Please try again shortly or pick another model."
_GONE = "Selected model is no longer available. Please choose another model."
_UPSTREAM = "The language model service had a problem. Please try again."


def _llm_error_to_http(exc: Exception) -> HTTPException:
    """Map LLM provider errors to safe client messages. Details stay in logs."""
    if isinstance(exc, fallback.AllModelsBusy):
        return HTTPException(status_code=429, detail=exc.message, headers={"Retry-After": str(exc.retry_after)})
    message = str(exc).lower()
    if openai is not None:
        if isinstance(exc, openai.RateLimitError):
            return HTTPException(status_code=429, detail=_BUSY)
        if isinstance(exc, openai.NotFoundError) or (isinstance(exc, openai.BadRequestError) and "decommissioned" in message):
            return HTTPException(status_code=400, detail=_GONE)
        if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError, openai.APIStatusError)):
            return HTTPException(status_code=502, detail=_UPSTREAM)
    if "decommissioned" in message or "model_not_found" in message:
        return HTTPException(status_code=400, detail=_GONE)
    if "rate limit" in message or "rate_limit" in message:
        return HTTPException(status_code=429, detail=_BUSY)
    return HTTPException(status_code=502, detail=_UPSTREAM)


# ---------------------------------------------------------------------------
# Storage: Qdrant for vectors, Postgres or SQLite for usage, documents and jobs
# ---------------------------------------------------------------------------

app_db = db.open_db(settings.device_token_limit)
qdrant_client, qdrant_mode = store.connect()

MAX_DOCUMENTS_PER_DEVICE = int(os.getenv("MAX_DOCUMENTS_PER_DEVICE", "10"))
MAX_ACTIVE_UPLOADS_PER_DEVICE = 2
KB_TTL_DAYS = float(os.getenv("KB_TTL_DAYS", "7"))
CLEANUP_INTERVAL_SECONDS = float(os.getenv("CLEANUP_INTERVAL_MINUTES", "60")) * 60
_background_tasks: set[asyncio.Task] = set()


# Set in lifespan(). Read-only, so it's safe to share; LLMs are created per request.
embedder: embeddings.HostedEmbedder | embeddings.LocalEmbedder | None = None


def current_device(device_id: str = Depends(require_device)) -> str:
    """Verified device id; also records activity for the inactivity cleanup."""
    app_db.touch(device_id)
    return device_id


def recover_interrupted_uploads() -> None:
    """Settle uploads that a restart cut off, and remove what they half-saved."""
    for job in app_db.interrupted_jobs():
        device_id, doc_id = job["device_id"], job["doc_id"]
        if doc_id and app_db.get_document(device_id, doc_id):
            app_db.update_job(job["job_id"], "done")  # Only the last status update was lost.
            continue
        if doc_id:
            _discard_document(device_id, doc_id)
        app_db.update_job(job["job_id"], "failed", "The server restarted. Please upload the file again.")
        logger.warning("Upload job %s was interrupted by a restart", job["job_id"])


async def _cleanup_loop() -> None:
    """Delete knowledge bases of devices inactive for KB_TTL_DAYS."""
    while True:
        try:
            # Qdrant Cloud suspends free clusters after a week without use, so
            # make sure a quiet demo still sends it a request every run.
            await run_in_threadpool(store.keep_alive, qdrant_client)
        except Exception:
            logger.exception("Qdrant keep-alive failed")
        try:
            await run_in_threadpool(cleanup_stale_devices)
        except Exception:
            logger.exception("Cleanup run failed")
        await asyncio.sleep(CLEANUP_INTERVAL_SECONDS)


def cleanup_stale_devices() -> int:
    stale = app_db.stale_devices(KB_TTL_DAYS * 86400)
    for device_id in stale:
        store.delete_points(qdrant_client, device_id)
        app_db.delete_documents(device_id)
        pdfs.forget(device_id)
    app_db.prune_orphan_pdfs()
    app_db.prune_jobs(86400)
    app_db.prune_usage()
    if stale:
        logger.info("Cleanup removed knowledge bases of %s inactive devices", len(stale))
    return len(stale)


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------


class HistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=settings.max_message_chars * 4)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=settings.max_message_chars)
    model_id: str = Field(max_length=100)
    use_rag: bool = True
    # Earlier turns of the conversation, oldest first. The server trims it.
    history: List[HistoryItem] = Field(default_factory=list, max_length=40)
    # Two document ids to compare. A message can also ask for a comparison in words.
    compare: List[Annotated[str, Field(max_length=64)]] | None = Field(default=None, min_length=2, max_length=2)


def _retrieve(device_id: str, query: str) -> list[NodeWithScore]:
    hits = store.search(qdrant_client, embedder, device_id, query, max(rag.RAG_CANDIDATES, rag.RAG_TOP_K))
    return [NodeWithScore(node=TextNode(text=h.text, metadata=h.metadata), score=h.similarity) for h in hits]


@dataclass
class Prepared:
    """A question that's ready to be sent to a model."""

    messages_for: Callable[[str], list[ChatMessage]]  # the prompt names the model that answers, so it's built per model
    sources: list[rag.Source]
    extra: dict[str, Any] = field(default_factory=dict)  # more fields for the answer
    fallbacks: Sequence[str] = fallback.FALLBACK_MODELS


def _prepare_comparison(body: ChatRequest, model_id: str, device_id: str):
    """Like _prepare, for a message that compares two documents. None if it's a normal question."""
    documents = app_db.list_documents(device_id)
    chosen = body.compare or []
    if chosen and (chosen[0] == chosen[1] or not {d.doc_id for d in documents}.issuperset(chosen)):
        raise HTTPException(status_code=404, detail="Pick two different documents from your list to compare.")
    asked = compare.detect(body.message, documents, chosen)
    if asked is None:
        return None
    if asked.documents is None:
        return _canned(compare.WHICH_TWO_MESSAGE.format(count=len(documents)))
    found = compare.build(qdrant_client, embedder, device_id, asked.documents, asked.topic, model_id)
    info = {"comparison": {"documents": list(found.names), "note": found.note}}
    logger.info("Comparing: versions=%s sections=%s partial=%s", found.versions, len(found.sections), found.partial)
    if not found.sections:
        a, b = found.names
        return {**_canned(compare.SAME_TEXT_MESSAGE.format(a=a, b=b)), **info}
    _, sources = compare.build_messages(found, body.message, model_id)
    _add_thumbnails(device_id, sources)

    def messages_for(model: str) -> list[ChatMessage]:
        return compare.build_messages(found, body.message, model)[0]

    return Prepared(messages_for, sources, info, compare.FALLBACK_MODELS)


def _add_thumbnails(device_id: str, sources: list[rag.Source]) -> None:
    thumbnails = app_db.figure_thumbnails(device_id, [s.figure_id for s in sources if s.figure_id])
    for source in sources:
        source.image = thumbnails.get(source.figure_id or "")


def _prepare(body: ChatRequest, model_id: str, device_id: str):
    """Retrieval and prompt building. Returns a canned answer dict, or a Prepared question."""
    has_documents = body.use_rag and app_db.has_documents(device_id)
    small_talk = smalltalk.reply(body.message, model_id, body.use_rag, has_documents)
    if small_talk:
        return _canned(small_talk)
    history = rag.trim_history([rag.Turn(h.role, h.content) for h in body.history])
    context = None
    if body.use_rag:
        if not has_documents:
            return _canned(rag.EMPTY_KB_MESSAGE)
        comparison = _prepare_comparison(body, model_id, device_id)
        if comparison:
            return comparison
        query = rag.retrieval_query(body.message, history)
        nodes = _retrieve(device_id, query)
        context = rag.build_context(rag.select_nodes(nodes, query))
        _add_thumbnails(device_id, context.sources)
        if not context.sources:
            logger.info("No chunk passed the similarity cutoff (top=%s)", _top_score(nodes))
            return _canned(rag.NOT_FOUND_MESSAGE)
        logger.info("Retrieved %s chunks, scores=%s", len(context.sources), [s.score for s in context.sources])

    def messages_for(model: str) -> list[ChatMessage]:
        return rag.build_messages(rag.build_system_prompt(model, body.use_rag), history, body.message, context)

    return Prepared(messages_for, context.sources if context else [])


def _answer(body: ChatRequest, model_id: str, device_id: str) -> dict:
    """Blocking RAG/chat work. Runs in a worker thread, never on the event loop."""
    prepared = _prepare(body, model_id, device_id)
    if isinstance(prepared, dict):
        return prepared
    messages_for = prepared.messages_for
    response, answered_by = fallback.call(model_id, lambda m: rag.get_llm(m).chat(messages_for(m)), prepared.fallbacks)
    answer = rag.finalize(response, messages_for(answered_by), prepared.sources)
    return {**answer.as_dict(), "model_id": answered_by, **prepared.extra}


def _canned(text: str) -> dict:
    return {"text": text, "thought_process": None, "tokens_used_this_turn": 0, "sources": [], "model_id": None}


def _top_score(nodes) -> float | None:
    scores = [n.score for n in nodes if getattr(n, "score", None) is not None]
    return round(max(scores), 4) if scores else None


@app.get("/health")
@limiter.exempt
async def health():
    """Liveness: the process is up."""
    return {"status": "ok"}


@app.get("/ready")
@limiter.exempt
async def ready():
    """Readiness: the embedding model is set up and Qdrant answers."""
    try:
        await run_in_threadpool(qdrant_client.collection_exists, store.COLLECTION)
        qdrant_ok = True
    except Exception:
        logger.exception("Qdrant readiness check failed")
        qdrant_ok = False
    ok = embedder is not None and qdrant_ok
    body = {"status": "ready" if ok else "starting", "embedding_model": embedder is not None, "qdrant": qdrant_ok}
    return JSONResponse(status_code=200 if ok else 503, content=body)


@app.get("/api/models")
async def list_models(request: Request):
    return {
        "models": list(settings.allowed_models),
        "default": settings.default_model,
        # Seconds a voice question may last; null hides the mic button.
        "voice_max_seconds": voice.MAX_SECONDS if voice.enabled() else None,
    }


@app.post("/api/session")
@limiter.limit(settings.rate_limit_session, key_func=ip_rate_key)
def create_session(request: Request):
    """Issue a new device id plus a signed token that proves ownership of it."""
    session = issue_device_session()
    app_db.touch(session["device_id"])
    logger.info("Issued device session ip=%s", client_ip(request))
    return {**session, "token_limit": settings.device_token_limit}


@app.get("/api/usage")
def usage(request: Request, device_id: str = Depends(current_device)):
    return {"tokens_used": app_db.used(device_id), "token_limit": settings.device_token_limit}


@app.post("/api/chat")
@limiter.limit(settings.rate_limit_chat, key_func=device_rate_key)
@limiter.limit(settings.rate_limit_chat_per_ip, key_func=ip_rate_key)
async def chat(request: Request, body: ChatRequest, device_id: str = Depends(current_device)):
    model_id = validate_model(body.model_id)
    await run_in_threadpool(app_db.ensure_available, device_id)

    try:
        result = await run_in_threadpool(_answer, body, model_id, device_id)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Chat failed request_id=%s model=%s use_rag=%s", _request_id(request), model_id, body.use_rag)
        raise _llm_error_to_http(e) from e

    tokens_used = result["tokens_used_this_turn"]
    tokens_total = await run_in_threadpool(app_db.add, device_id, tokens_used)
    logger.info(
        "Chat ok request_id=%s model=%s answered_by=%s tokens=%s",
        _request_id(request),
        model_id,
        result["model_id"],
        tokens_used,
    )
    return {**result, "tokens_used_total": tokens_total, "token_limit": settings.device_token_limit}


class _EventStream(StreamingResponse):
    """Closes its generator as soon as the client disconnects.

    Otherwise a generator that was waiting to send stays open until garbage
    collection, and the model keeps writing an answer nobody will read.
    """

    media_type = "text/event-stream"

    async def stream_response(self, send) -> None:
        try:
            await super().stream_response(send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/chat/stream")
@limiter.limit(settings.rate_limit_chat, key_func=device_rate_key)
@limiter.limit(settings.rate_limit_chat_per_ip, key_func=ip_rate_key)
async def chat_stream(request: Request, body: ChatRequest, device_id: str = Depends(current_device)):
    """Same as /api/chat, streamed as server-sent events.

    Events: ``sources`` (list), ``thought`` / ``delta`` ({"text"}), then ``done``
    (the full answer, like /api/chat) or ``error`` ({"detail", "status"}).
    ``model_id`` in the answer is the model that wrote it, which differs from the
    requested one when that was busy.
    """
    model_id = validate_model(body.model_id)
    await run_in_threadpool(app_db.ensure_available, device_id)
    request_id = _request_id(request)
    try:
        prepared = await run_in_threadpool(_prepare, body, model_id, device_id)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Retrieval failed request_id=%s", request_id)
        raise _llm_error_to_http(e) from e

    async def events():
        if isinstance(prepared, dict):
            yield _sse("sources", [])
            used = await run_in_threadpool(app_db.used, device_id)
            totals = {"tokens_used_total": used, "token_limit": settings.device_token_limit}
            yield _sse("done", {**prepared, **totals})
            return

        messages: list[ChatMessage] = []
        yield _sse("sources", [s.as_dict() for s in prepared.sources])
        parts: list[str] = []
        reasoning: list[str] = []
        last = None
        counted = stopped = False
        responses = rag.collect_responses()

        def settle() -> None:
            """The answer ended early: stop the model, then charge for what it wrote."""
            for response in responses:
                with contextlib.suppress(Exception):
                    response.close()
            app_db.add(device_id, rag.estimate_tokens([m.content or "" for m in messages] + reasoning + parts))

        try:
            failure = None
            for answered_by in fallback.candidates(model_id, prepared.fallbacks):
                messages = prepared.messages_for(answered_by)
                try:
                    stream = await run_in_threadpool(rag.get_llm(answered_by).stream_chat, messages)
                    async for chunk in iterate_in_threadpool(stream):
                        last = chunk
                        thought = rag.reasoning_delta(chunk.raw)
                        if thought:
                            reasoning.append(thought)
                            yield _sse("thought", {"text": thought})
                        if chunk.delta:
                            parts.append(chunk.delta)
                            yield _sse("delta", {"text": chunk.delta})
                    break
                except Exception as e:
                    # Once text is on screen, another model can't take over mid-answer.
                    if not fallback.should_switch(answered_by, e) or parts or reasoning:
                        raise
                    failure = e
            else:
                raise fallback.give_up(model_id, failure, prepared.fallbacks) from failure

            final = ChatResponse(
                message=ChatMessage(role=MessageRole.ASSISTANT, content="".join(parts)),
                raw=last.raw if last is not None else None,
                additional_kwargs=(last.additional_kwargs if last is not None else {}) or {},
            )
            answer = rag.finalize(final, messages, prepared.sources, "".join(reasoning))
            total = await run_in_threadpool(app_db.add, device_id, answer.tokens_used)
            counted = True
            logger.info(
                "Chat stream ok request_id=%s model=%s answered_by=%s tokens=%s",
                request_id,
                model_id,
                answered_by,
                answer.tokens_used,
            )
            totals = {"tokens_used_total": total, "token_limit": settings.device_token_limit}
            yield _sse("done", {**answer.as_dict(), "model_id": answered_by, **prepared.extra, **totals})
        except Exception as e:
            logger.exception("Chat stream failed request_id=%s model=%s", request_id, model_id)
            http = _llm_error_to_http(e)
            yield _sse("error", {"detail": http.detail, "status": http.status_code, "request_id": request_id})
        except (asyncio.CancelledError, GeneratorExit):
            # The user pressed Stop or closed the page.
            stopped = True
            logger.info("Chat stream stopped request_id=%s model=%s", request_id, model_id)
            raise
        finally:
            if not counted and (stopped or parts or reasoning):
                # Not awaited, because a disconnect cancels this task.
                asyncio.get_running_loop().run_in_executor(None, settle)

    return _EventStream(
        events(),
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-ID": request_id},
    )


# ---------------------------------------------------------------------------
# Voice: a short recording in, its text out. Nothing is stored; the client puts
# the text in the chat box so it can be edited before it's sent.
# ---------------------------------------------------------------------------


@app.post("/api/transcribe")
async def transcribe(request: Request, file: UploadFile = File(...), device_id: str = Depends(current_device)):
    if not voice.enabled():
        raise HTTPException(status_code=404, detail="Voice questions are turned off.")
    await run_in_threadpool(app_db.ensure_available, device_id)
    try:
        audio = await file.read(voice.MAX_AUDIO_BYTES + 1)
    finally:
        await file.close()
    if len(audio) > voice.MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail=f"That recording is too long. The limit is {voice.MAX_SECONDS} seconds.")
    voice.audio_type(audio)  # reject anything that isn't audio before it costs a request
    voice.spend_allowance(limiter.limiter, device_rate_key(request), ip_rate_key(request))
    text = await run_in_threadpool(voice.transcribe, audio)
    logger.info("Transcribed request_id=%s bytes=%s chars=%s", _request_id(request), len(audio), len(text))
    return {"text": text}


# ---------------------------------------------------------------------------
# Upload: validated and saved in the request, parsed and indexed in the
# background. The client polls GET /api/upload/{job_id}.
# ---------------------------------------------------------------------------


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _index_documents(device_id: str, doc_id: str, file_name: str, documents) -> int:
    """Chunk, embed and store documents for one device. Returns the chunk count."""
    # Internal ids shouldn't influence embeddings or reach the prompt.
    private_keys = [store.DEVICE_KEY, store.DOC_KEY, "figure_id", "content_type"]
    # Pages normally carry their number from the parser; fall back to order.
    paged = len(documents) > 1
    for number, doc in enumerate(documents, start=1):
        doc.metadata.update({store.DEVICE_KEY: device_id, store.DOC_KEY: doc_id, "file_name": file_name})
        if paged:
            doc.metadata.setdefault("page", number)
        doc.excluded_embed_metadata_keys = list({*doc.excluded_embed_metadata_keys, *private_keys})
        doc.excluded_llm_metadata_keys = list({*doc.excluded_llm_metadata_keys, *private_keys})
    nodes = rag.split_documents(documents)
    passages = (
        store.Passage(n.get_content(), n.get_content(MetadataMode.EMBED), {**n.metadata, "position": position})
        for position, n in enumerate(nodes)
    )
    store.add_passages(qdrant_client, embedder, passages)
    return len(nodes)


async def _describe_figures(job_id: str, device_id: str, doc_id: str, parsed: ingest.ParsedDocument) -> tuple[list, int]:
    """Describe figures with the vision model. Returns (Documents to index, tokens used).

    Adds each figure's position to ``parsed.regions``.
    """
    documents, tokens = [], 0
    regions = parsed.regions
    give_up_at = time.monotonic() + vision.MAX_WAIT_SECONDS

    async def on_wait() -> None:
        await run_in_threadpool(app_db.update_job, job_id, "processing", _WAITING_FOR_VISION)

    for figure in parsed.figures:
        if await run_in_threadpool(app_db.used, device_id) + tokens >= settings.device_token_limit:
            logger.info("Token budget reached; skipping remaining figures")
            break
        try:
            description = await vision.describe_with_retry(figure.data, give_up_at, on_wait)
        except vision.VisionBusy:
            logger.warning("Vision rate limit won't clear in time; skipping remaining figures")
            break
        except Exception:
            logger.warning("Could not describe figure %s", figure.name, exc_info=True)
            continue
        tokens += description.tokens
        if not description.text:
            logger.warning("Empty description for figure %s", figure.name)
            continue
        try:
            thumbnail = await run_in_threadpool(vision.thumbnail_data_url, figure.data)
        except Exception:
            logger.warning("Could not make a thumbnail of figure %s", figure.name, exc_info=True)
            continue
        figure_id = uuid.uuid4().hex
        await run_in_threadpool(app_db.add_figure, device_id, figure_id, doc_id, figure.page, thumbnail)
        if figure.box:
            regions.setdefault(figure.page, []).append({"figure_id": figure_id, "box": figure.box})
        documents.append(
            LlamaDocument(
                text=f"Image on page {figure.page}: {description.text}",
                metadata={"page": figure.page, "content_type": "figure", "figure_id": figure_id},
            )
        )
    return documents, tokens


_WAITING_FOR_VISION = "Images are taking longer than usual to read. Waiting to try again."


def _missing_images_note(unread: int, extra: int) -> str | None:
    """What to tell the user about images that answers won't include."""
    notes = []
    if unread:
        subject, them = ("1 image", "it") if unread == 1 else (f"{unread} images", "them")
        notes.append(
            f"{subject} couldn't be read, so answers won't include {them}. "
            "To try again, remove this document and upload it later."
        )
    if extra:
        notes.append(f"Only the first {vision.MAX_FIGURES_PER_DOCUMENT} images in a document are read; {extra} more left out.")
    return " ".join(notes) or None


async def _add_overview(job_id: str, device_id: str, doc_id: str, sha256: str, documents) -> None:
    """Give a saved document its summary and suggested questions, if that's possible right now."""
    try:
        if not overview.enabled():
            return
        # An identical file, such as the sample report, doesn't need a second model call.
        ready = await run_in_threadpool(app_db.overview_of_same_file, sha256)
        if not overview.is_current(ready):
            text = "\n\n".join(d.text for d in documents)
            if len(text) < overview.MIN_CHARS:
                return
            if await run_in_threadpool(app_db.used, device_id) >= settings.device_token_limit:
                return
            if not overview.spend_allowance(limiter.limiter):
                logger.info("Overview allowance used up; skipping job=%s", job_id)
                return
            await run_in_threadpool(app_db.update_job, job_id, "processing", "Writing a short summary.")
            written, tokens = await overview.write_with_retry(overview.excerpt(text))
            await run_in_threadpool(app_db.add, device_id, tokens)
            if not written:
                logger.warning("The model returned no usable overview job=%s", job_id)
                return
            ready = written.as_json()
        await run_in_threadpool(app_db.save_overview, device_id, doc_id, ready)
    except Exception:
        # The document is already indexed and usable without one.
        logger.warning("Could not write an overview job=%s", job_id, exc_info=True)


def _discard_document(device_id: str, doc_id: str) -> None:
    store.delete_points(qdrant_client, device_id, doc_id)
    app_db.delete_document(device_id, doc_id)
    pdfs.forget(device_id, doc_id)


def _keep_pdf(device_id: str, doc_id: str, path: str) -> None:
    """Keep the original so citations can open it. Without it, they show the excerpt as text."""
    try:
        pdfs.save(app_db, device_id, doc_id, path)
    except Exception:
        logger.exception("Could not keep the PDF of document %s", doc_id)
        with contextlib.suppress(Exception):
            app_db.delete_pdf(device_id, doc_id)


def _save_regions(device_id: str, doc_id: str, regions: dict[int, list[dict]]) -> None:
    for page, items in regions.items():
        app_db.save_regions(device_id, doc_id, page, json.dumps(items, ensure_ascii=False))


async def _process_upload(job_id: str, device_id: str, file_name: str, sha256: str, path: str, suffix: str) -> None:
    doc_id = uuid.uuid4().hex
    try:
        # Saved up front so a restart can find and remove a half-indexed document.
        await run_in_threadpool(app_db.update_job, job_id, "processing", None, doc_id)
        try:
            parsed = await ingest.parse_document(path, suffix)
        except Exception:
            logger.exception("Parsing failed job=%s", job_id)
            await run_in_threadpool(
                app_db.update_job, job_id, "failed", "We couldn't read that document. Please check the file and try again."
            )
            return

        figure_docs, vision_tokens = await _describe_figures(job_id, device_id, doc_id, parsed)
        if vision_tokens:
            await run_in_threadpool(app_db.add, device_id, vision_tokens)
        documents = [d for d in parsed.pages if d.text.strip()] + figure_docs
        unread = len(parsed.figures) - len(figure_docs) + parsed.failed_figures
        if not documents:
            detail = (
                "We couldn't read the images in that file right now. Please try again later."
                if unread
                else "We couldn't find any readable content in that document."
            )
            await run_in_threadpool(app_db.update_job, job_id, "failed", detail)
            return
        if suffix == ".pdf":
            await run_in_threadpool(_keep_pdf, device_id, doc_id, path)
            await run_in_threadpool(_save_regions, device_id, doc_id, parsed.regions)
        chunks = await run_in_threadpool(_index_documents, device_id, doc_id, file_name, documents)
        note = _missing_images_note(unread, parsed.extra_figures)
        if note:
            await run_in_threadpool(app_db.save_note, device_id, doc_id, note)
        saved_id = doc_id
        if not await run_in_threadpool(app_db.add_document, device_id, doc_id, file_name, sha256, chunks):
            # The same file finished in a parallel upload: keep that copy.
            await run_in_threadpool(_discard_document, device_id, doc_id)
            existing = await run_in_threadpool(app_db.find_by_hash, device_id, sha256)
            saved_id = existing.doc_id if existing else doc_id
        else:
            await _add_overview(job_id, device_id, doc_id, sha256, documents)
        await run_in_threadpool(app_db.update_job, job_id, "done", None, saved_id)
        logger.info(
            "Indexed upload job=%s chunks=%s figures=%s unread=%s vision_tokens=%s",
            job_id,
            chunks,
            len(figure_docs),
            unread,
            vision_tokens,
        )
    except Exception:
        logger.exception("Indexing failed job=%s", job_id)
        # Don't leave half-indexed chunks behind.
        with contextlib.suppress(Exception):
            await run_in_threadpool(_discard_document, device_id, doc_id)
        with contextlib.suppress(Exception):
            await run_in_threadpool(app_db.update_job, job_id, "failed", "Something went wrong while indexing. Please try again.")
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)


def _check_upload_allowed(device_id: str) -> None:
    if app_db.active_jobs(device_id) >= MAX_ACTIVE_UPLOADS_PER_DEVICE:
        raise HTTPException(status_code=429, detail="Please wait for your current uploads to finish.")
    if app_db.document_count(device_id) >= MAX_DOCUMENTS_PER_DEVICE:
        raise HTTPException(
            status_code=409,
            detail=f"You can keep up to {MAX_DOCUMENTS_PER_DEVICE} documents. Remove one to add another.",
        )
    if not app_db.has_documents(device_id) and app_db.knowledge_base_count() >= settings.max_knowledge_bases:
        logger.warning("Knowledge base cap reached; rejecting new device upload")
        raise HTTPException(status_code=503, detail="The demo is at capacity right now. Please try again later.")


@app.post("/api/upload", status_code=202)
@limiter.limit(settings.rate_limit_upload, key_func=device_rate_key)
@limiter.limit(settings.rate_limit_upload_per_ip, key_func=ip_rate_key)
async def upload(
    request: Request,
    file: UploadFile = File(...),
    device_id: str = Depends(current_device),
):
    reject_oversized_request(request)
    safe_name, suffix = validate_upload_name(file.filename)

    await run_in_threadpool(_check_upload_allowed, device_id)

    temp_file_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file_path = temp_file.name
            size = await save_upload_with_limit(file, suffix, temp_file)
        sha256 = await run_in_threadpool(_sha256, temp_file_path)
    except BaseException:
        if temp_file_path:
            with contextlib.suppress(OSError):
                os.remove(temp_file_path)
        raise
    finally:
        await file.close()

    existing = await run_in_threadpool(app_db.find_by_hash, device_id, sha256)
    if existing:
        # Documents added before PDFs were kept get theirs when the file is uploaded again.
        if suffix == ".pdf" and await run_in_threadpool(app_db.pdf_size, device_id, existing.doc_id) is None:
            await run_in_threadpool(_keep_pdf, device_id, existing.doc_id, temp_file_path)
        os.remove(temp_file_path)
        return JSONResponse(
            status_code=200,
            content={"status": "duplicate", "filename": existing.file_name, "document": existing.as_dict()},
        )

    job_id = await run_in_threadpool(app_db.create_job, device_id, safe_name)
    task = asyncio.create_task(_process_upload(job_id, device_id, safe_name, sha256, temp_file_path, suffix))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    logger.info("Queued upload request_id=%s job=%s bytes=%s type=%s", _request_id(request), job_id, size, suffix)
    return {"status": "queued", "job_id": job_id, "filename": safe_name}


@app.get("/api/upload/{job_id}")
@limiter.exempt
def upload_status(job_id: str, device_id: str = Depends(current_device)):
    job = app_db.get_job(device_id, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Upload not found.")
    document = app_db.get_document(device_id, job["doc_id"]) if job["doc_id"] else None
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "filename": job["file_name"],
        "detail": job["detail"],
        "document": document.as_dict() if document else None,
    }


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


@app.get("/api/documents")
def list_documents(request: Request, device_id: str = Depends(current_device)):
    return {
        "documents": [d.as_dict() for d in app_db.list_documents(device_id)],
        "max_documents": MAX_DOCUMENTS_PER_DEVICE,
    }


@app.get("/api/documents/{doc_id}/file")
@limiter.limit(pdfs.RATE_LIMIT, key_func=device_rate_key)
def document_file(request: Request, doc_id: str, device_id: str = Depends(current_device)):
    """The original PDF, for its owner only."""
    path = pdfs.fetch(app_db, device_id, doc_id) if app_db.get_document(device_id, doc_id) else None
    if not path:
        raise HTTPException(status_code=404, detail="The original file isn't available for this document.")
    headers = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
    return FileResponse(path, media_type="application/pdf", headers=headers)


@app.get("/api/documents/{doc_id}/pages/{page}/regions")
def page_regions(request: Request, doc_id: str, page: int, device_id: str = Depends(current_device)):
    """Where text and figures sit on a page, for highlighting pages without selectable text."""
    if not app_db.get_document(device_id, doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"regions": json.loads(app_db.get_regions(device_id, doc_id, page) or "[]")}


@app.delete("/api/documents/{doc_id}")
@limiter.limit(settings.rate_limit_clear, key_func=device_rate_key)
def delete_document(request: Request, doc_id: str, device_id: str = Depends(current_device)):
    if not app_db.get_document(device_id, doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    _discard_document(device_id, doc_id)
    return {"status": "deleted", "doc_id": doc_id}


@app.post("/api/clear")
@limiter.limit(settings.rate_limit_clear, key_func=device_rate_key)
def clear(request: Request, device_id: str = Depends(current_device)):
    store.delete_points(qdrant_client, device_id)
    app_db.delete_documents(device_id)
    pdfs.forget(device_id)
    return {"status": "cleared"}
