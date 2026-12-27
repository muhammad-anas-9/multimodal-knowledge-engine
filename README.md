# Multimodal RAG Assistant

Chat with your documents. Upload PDFs, Office files, text or images; they're
parsed with LlamaParse, embedded locally with FastEmbed (`bge-small-en-v1.5`),
stored in Qdrant, and answered by Groq-hosted models with numbered citations.

**Multimodal:** images, charts and figures (uploaded directly or embedded in
PDFs) are described by a Groq vision model (`VISION_MODEL`, default
`qwen/qwen3.8-27b`). The descriptions are indexed next to the page text, so
questions about a chart find it, and the answer shows the image as a source.
When Groq's rate limit is reached the upload waits and retries, and the document
list says if any image still couldn't be read.

**Voice:** tap the mic, ask out loud, and the text appears in the chat box to
check before sending. Recordings go to Whisper on Groq and aren't stored by the
app. The default limits stay inside Groq's Free plan; when they run out, voice
pauses with a message and typing keeps working. Browsers only allow the
microphone on HTTPS or `localhost`.

**Citations:** click a citation to open the PDF page it came from, with the
passage highlighted. Scanned pages have no text to search, so they use the
positions LlamaParse reports. Other file types show the excerpt as text.

- **Backend:** FastAPI (`backend/`)
- **Frontend:** Next.js + React + Tailwind (`frontend/`)
- **Vector DB:** Qdrant (server, Qdrant Cloud, or embedded)

## How it works

```
Browser ──▶ POST /api/session        device id + signed token (stored in localStorage)
        ──▶ POST /api/upload         validate, save, return job id (202)
              └─ background job      LlamaParse pages + figures → vision descriptions
                                     → markdown chunking → embed → Qdrant (payload: device_id, kb_doc_id)
        ──▶ GET  /api/upload/{id}    poll job status
        ──▶ POST /api/chat/stream    (or /api/chat) retrieve top-k chunks for this device only
                                     → drop chunks under the similarity cutoff
                                     → one Groq call with numbered excerpts + recent history
                                     → answer streamed as SSE, then sources and token usage
        ──▶ POST /api/transcribe     voice question → text (nothing stored, not sent to chat yet)
        ──▶ GET  /api/documents/{id}/file                    original PDF, for its owner only
        ──▶ GET  /api/documents/{id}/pages/{n}/regions       text and figure positions on a page
        ──▶ GET  /api/documents, DELETE /api/documents/{id}, POST /api/clear
```

Each device only ever sees its own chunks: every Qdrant read and delete is
filtered by the verified `device_id`. Token usage, the document list and
upload jobs are stored in Postgres (`DATABASE_URL`), or in a SQLite file
(`APP_DB_PATH`) when that isn't set. Original PDFs are kept there too, up to
`PDF_STORAGE_MB` in total (oldest removed first), and deleted with their
document. Knowledge bases of devices
inactive for `KB_TTL_DAYS` are deleted automatically.

## Quick start with Docker

```bash
cp backend/.env.example backend/.env
# set GROQ_API_KEY, LLAMA_CLOUD_API_KEY and DEVICE_TOKEN_SECRET in backend/.env
docker compose up --build
```

Open http://localhost:3000. The API is on http://localhost:8000
(`/health`, `/ready`, `/docs`).

## Running without Docker

Backend (Python 3.11+):

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env   # fill in the keys
uvicorn main:app --reload
```

Without `QDRANT_URL` the API uses in-memory Qdrant (data is lost on restart).
For local persistence either run Qdrant (`docker run -p 6333:6333 qdrant/qdrant`
and set `QDRANT_URL=http://localhost:6333`) or set `QDRANT_PATH=./qdrant_storage`.

Frontend (Node 22):

```bash
cd frontend
npm ci
echo "NEXT_PUBLIC_API_URL=http://localhost:8000" > .env.local
npm run dev
```

## Configuration

All backend settings are documented in [`backend/.env.example`](backend/.env.example).
The ones you must set in production:

| Variable | Why |
|---|---|
| `GROQ_API_KEY`, `LLAMA_CLOUD_API_KEY` | Provider keys |
| `DEVICE_TOKEN_SECRET` | Signs device sessions; without it sessions reset on restart |
| `FRONTEND_ORIGINS` | CORS allowlist, e.g. `https://yourapp.vercel.app` |
| `TRUSTED_PROXY_HOPS` | `1` behind Railway/Render/Heroku/Fly so rate limits see real IPs |
| `QDRANT_URL`, `QDRANT_API_KEY` | Persistent vector storage (Qdrant Cloud free tier works) |
| `DATABASE_URL` | Postgres for the document list, usage and jobs (Neon free tier works). Needed on hosts that wipe their disk, like Heroku. With a persistent volume, a SQLite file at `APP_DB_PATH` works instead |

Documents survive a restart only when **both** Qdrant and the database are
persistent, and `DEVICE_TOKEN_SECRET` is set.

The frontend needs `NEXT_PUBLIC_API_URL` at build time.

Run the API with **one worker** (see `Procfile`): upload jobs, rate-limit
counters and the cleanup loop live in the process.

## Tests and checks

```bash
cd backend && ruff check . && pytest -q        # Groq, LlamaParse and embeddings are stubbed
cd frontend && npm run typecheck && npm test && npm run build
```

CI runs the same checks on every push and pull request
(`.github/workflows/ci.yml`).

## Repository layout

```
backend/    FastAPI app: main.py (routes), rag.py (prompting/retrieval), ingest.py (parsing),
            vision.py (image descriptions), voice.py (speech to text), store.py (Qdrant), db.py (Postgres/SQLite),
            pdfs.py (original PDFs),
            security.py (sessions, limits, uploads)
frontend/   Next.js app: app/page.tsx, components/nexus-dashboard.tsx, components/pdf-viewer.tsx, lib/api.ts,
            lib/passage.ts (finding a passage on a page)
legacy/     The original Streamlit prototype and scripts (not used)
```

Built by Anas.
