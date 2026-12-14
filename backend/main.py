import logging
import os
import re
import warnings
import tempfile
from pathlib import Path
from typing import Any, List

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", module="pydantic")

import tiktoken
from dotenv import load_dotenv
from fastembed import TextEmbedding
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.llms.groq import Groq
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_parse import LlamaParse
from pydantic import BaseModel, Field, PrivateAttr
from qdrant_client import QdrantClient
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

# Security settings read the environment, so import them after load_dotenv.
from security import (  # noqa: E402
    DEVICE_ID_HEADER,
    DEVICE_TOKEN_HEADER,
    client_ip,
    collection_name_for,
    device_rate_key,
    ip_rate_key,
    issue_device_session,
    new_request_id,
    reject_oversized_request,
    require_device,
    save_upload_with_limit,
    settings,
    token_ledger,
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

limiter = Limiter(key_func=ip_rate_key, default_limits=[settings.rate_limit_default])

app = FastAPI(title="Multimodal RAG Assistant API")
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)


# ---------------------------------------------------------------------------
# Request ids and safe error responses
# ---------------------------------------------------------------------------


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request.state.request_id = new_request_id()
    try:
        response = await call_next(request)
    except Exception:
        # Handled here (inside CORS) so the browser can still read the error.
        logger.exception("Unhandled error request_id=%s path=%s", request.state.request_id, request.url.path)
        return _error(request, 500, "Something went wrong on our side. Please try again.")
    response.headers["X-Request-ID"] = request.state.request_id
    return response


# Added last so it is the outermost middleware and every response,
# including errors, carries the CORS headers.
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.frontend_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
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


def _llm_error_to_http(exc: Exception) -> HTTPException:
    """Map LLM provider errors to safe client messages. Details stay in logs."""
    message = str(exc).lower()
    if openai is not None:
        if isinstance(exc, openai.RateLimitError):
            return HTTPException(status_code=429, detail="The model is busy right now. Please try again shortly or pick another model.")
        if isinstance(exc, openai.NotFoundError) or (
            isinstance(exc, openai.BadRequestError) and "decommissioned" in message
        ):
            return HTTPException(status_code=400, detail="Selected model is no longer available. Please choose another model.")
        if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError, openai.APIStatusError)):
            return HTTPException(status_code=502, detail="The language model service had a problem. Please try again.")
    if "decommissioned" in message or "model_not_found" in message:
        return HTTPException(status_code=400, detail="Selected model is no longer available. Please choose another model.")
    if "rate limit" in message or "rate_limit" in message:
        return HTTPException(status_code=429, detail="The model is busy right now. Please try again shortly or pick another model.")
    return HTTPException(status_code=502, detail="The language model service had a problem. Please try again.")


qdrant_client = QdrantClient(location=":memory:")
tokenizer = tiktoken.encoding_for_model("gpt-3.5-turbo").encode

class LocalFastEmbedEmbedding(BaseEmbedding):
    _model: TextEmbedding = PrivateAttr()

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", **kwargs: Any) -> None:
        super().__init__(model_name=model_name, **kwargs)
        self._model = TextEmbedding(model_name=model_name)

    def _get_query_embedding(self, query: str) -> List[float]:
        return next(self._model.query_embed(query)).tolist()

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> List[float]:
        return next(self._model.passage_embed([text])).tolist()

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return [vec.tolist() for vec in self._model.passage_embed(texts)]


Settings.embed_model = LocalFastEmbedEmbedding(model_name="BAAI/bge-small-en-v1.5")

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=settings.max_message_chars)
    model_id: str = Field(max_length=100)
    use_rag: bool = True


def parse_thought_process(text: str):
    match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    if match:
        thought_process = match.group(1).strip()
        clean_text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return thought_process, clean_text
    return None, text


def get_query_engine(collection_name: str):
    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
    )
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    return index.as_query_engine(similarity_top_k=5)


@app.get("/health")
@limiter.exempt
async def health():
    return {"status": "ok"}


@app.get("/api/models")
async def list_models(request: Request):
    return {"models": list(settings.allowed_models), "default": settings.default_model}


@app.post("/api/session")
@limiter.limit(settings.rate_limit_session, key_func=ip_rate_key)
async def create_session(request: Request):
    """Issue a new device id plus a signed token that proves ownership of it."""
    session = issue_device_session()
    logger.info("Issued device session ip=%s", client_ip(request))
    return {**session, "token_limit": settings.device_token_limit}


@app.get("/api/usage")
async def usage(request: Request, device_id: str = Depends(require_device)):
    return {"tokens_used": token_ledger.used(device_id), "token_limit": settings.device_token_limit}


@app.post("/api/chat")
@limiter.limit(settings.rate_limit_chat, key_func=device_rate_key)
@limiter.limit(settings.rate_limit_chat_per_ip, key_func=ip_rate_key)
async def chat(request: Request, body: ChatRequest, device_id: str = Depends(require_device)):
    model_id = validate_model(body.model_id)
    token_ledger.ensure_available(device_id)
    collection = collection_name_for(device_id)

    try:
        custom_system_prompt = (
            f"You are the 'Multimodal RAG Assistant', a powerful AI software application developed and engineered by Anas. "
            f"Your underlying foundation AI model is currently {model_id}. "
            f"CRITICAL INSTRUCTIONS: "
            f"1. If a user asks 'Who built this app?', 'Who created you?', or 'Who is your developer?', you must answer that the application was built by Anas. "
            f"2. If a user asks 'What model are you?', 'Are you Llama?', or 'Are you Qwen?', you must truthfully state that your underlying model is {model_id}, but you are running inside the Multimodal RAG Assistant built by Anas."
        )
        Settings.llm = Groq(model=model_id, system_prompt=custom_system_prompt)

        if body.use_rag:
            if not qdrant_client.collection_exists(collection):
                return {
                    "text": "The Knowledge Base is currently empty. Please upload a document first, or turn off RAG mode to chat normally.",
                    "thought_process": "",
                    "tokens_used_this_turn": 0,
                }

            query_engine = get_query_engine(collection)
            try:
                rag_context = query_engine.query(body.message)
                rag_text = str(rag_context)
            except Exception as e:
                if "No indexed document" in str(e):
                    return {
                        "text": "The Knowledge Base is currently empty. Please upload a document first, or turn off RAG mode to chat normally.",
                        "thought_process": "",
                        "tokens_used_this_turn": 0,
                    }
                raise

            messages = [
                ChatMessage(role=MessageRole.SYSTEM, content=custom_system_prompt),
                ChatMessage(role=MessageRole.USER, content=f"Based on this context:\n{rag_text}\n\nAnswer the user's question: {body.message}")
            ]
            raw_response = Settings.llm.chat(messages)
            response_text = str(raw_response)
        else:
            messages = [
                ChatMessage(role=MessageRole.SYSTEM, content=custom_system_prompt),
                ChatMessage(role=MessageRole.USER, content=body.message)
            ]
            raw_response = Settings.llm.chat(messages)
            response_text = str(raw_response)

        raw_text = response_text
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(
            "Chat failed request_id=%s model=%s use_rag=%s", _request_id(request), model_id, body.use_rag
        )
        raise _llm_error_to_http(e) from e

    thought_process, clean_text = parse_thought_process(raw_text)
    clean_text = re.sub(r"^\s*assistant:\s*", "", clean_text, flags=re.IGNORECASE)
    tokens_used = len(tokenizer(body.message)) + len(tokenizer(raw_text))
    tokens_total = token_ledger.add(device_id, tokens_used)

    return {
        "text": clean_text,
        "thought_process": thought_process,
        "tokens_used_this_turn": tokens_used,
        "tokens_used_total": tokens_total,
        "token_limit": settings.device_token_limit,
    }


@app.post("/api/upload")
@limiter.limit(settings.rate_limit_upload, key_func=device_rate_key)
@limiter.limit(settings.rate_limit_upload_per_ip, key_func=ip_rate_key)
async def upload(
    request: Request,
    file: UploadFile = File(...),
    device_id: str = Depends(require_device),
):
    reject_oversized_request(request)
    safe_name, suffix = validate_upload_name(file.filename)
    collection = collection_name_for(device_id)

    if not qdrant_client.collection_exists(collection):
        existing = len(qdrant_client.get_collections().collections)
        if existing >= settings.max_knowledge_bases:
            logger.warning("Knowledge base cap reached (%s); rejecting new device upload", existing)
            raise HTTPException(
                status_code=503,
                detail="The demo is at capacity right now. Please try again later.",
            )

    temp_file_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file_path = temp_file.name
            size = await save_upload_with_limit(file, suffix, temp_file)

        try:
            parser = LlamaParse(result_type="markdown")
            documents = parser.load_data(temp_file_path)
        except Exception as e:
            logger.exception("Parsing failed request_id=%s file_type=%s", _request_id(request), suffix)
            raise HTTPException(
                status_code=422,
                detail="We couldn't read that document. Please check the file and try again.",
            ) from e

        if not documents:
            raise HTTPException(
                status_code=422,
                detail="We couldn't find any readable content in that document.",
            )

        vector_store = QdrantVectorStore(
            client=qdrant_client,
            collection_name=collection,
        )
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        VectorStoreIndex.from_documents(documents, storage_context=storage_context)
        logger.info("Indexed upload request_id=%s bytes=%s type=%s", _request_id(request), size, suffix)
    finally:
        await file.close()
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)

    return {"status": "success", "filename": safe_name}


@app.post("/api/clear")
@limiter.limit(settings.rate_limit_clear, key_func=device_rate_key)
async def clear(request: Request, device_id: str = Depends(require_device)):
    collection = collection_name_for(device_id)
    if qdrant_client.collection_exists(collection):
        qdrant_client.delete_collection(collection_name=collection)
    return {"status": "cleared"}
