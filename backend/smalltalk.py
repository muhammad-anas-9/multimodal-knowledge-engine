"""Fixed replies for greetings, thanks and "what model are you".

These need no documents and no model. Smaller models also invent an answer when
asked who they are, so the reply comes from here. Only messages that are nothing
but small talk match; everything else goes through the normal chat path.
"""

from __future__ import annotations

import re
from typing import Optional

_NAMES = r"(?: (?:there|again|everyone|all|bot|assistant|buddy|man|bro|friend))?"
_GREETING = re.compile(
    rf"(?:hi+|hey+|hello+|hiya|yo|salam|salaam|as+alam[ou]? ?al[ae]ikum|good (?:morning|afternoon|evening)){_NAMES}"
    r"(?: how are (?:you|u)(?: doing)?(?: today)?)?"
)
_THANKS = re.compile(r"(?:ok |okay |great |perfect )?(?:thanks|thank (?:you|u)|thx|ty)(?: (?:so much|very much|a lot|again))?")
_YOU = r"(?:you|u)"
_ARE = r"(?:are|r)"
_IDENTITY = re.compile(
    rf"(?:(?:hi|hey|hello|so|and|ok) )?(?:"
    rf"(?:what|which) (?:(?:ai|llm|language) )?(?:model|ai|llm) (?:{_ARE} {_YOU}|is this|do (?:you|u) (?:use|run on))"
    r"(?: (?:using|running|running on|based on))?"
    rf"|(?:who|what) {_ARE} {_YOU}"
    rf"|who (?:built|made|created|developed|trained) (?:you|u|this|this app)"
    r")(?: exactly)?"
)


def _normalize(message: str) -> str:
    text = re.sub(r"[’']", "", message.lower())
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def reply(message: str, model_id: str, use_rag: bool, has_documents: bool) -> Optional[str]:
    """The fixed reply for a small-talk message, or None if it's a real question."""
    text = _normalize(message)
    if _IDENTITY.fullmatch(text):
        return (
            f"I'm the Multimodal RAG Assistant, built by Anas. Right now I'm running on {model_id}, "
            "and you can switch models in the sidebar."
        )
    if _THANKS.fullmatch(text):
        return "You're welcome!"
    if _GREETING.fullmatch(text):
        if not use_rag:
            return "Hi! What would you like to know?"
        if has_documents:
            return "Hi! What would you like to know about your documents?"
        return "Hi! Upload a document and I can answer questions about it, or turn off RAG mode to just chat."
    return None
