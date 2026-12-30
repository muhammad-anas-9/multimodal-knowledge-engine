# Multimodal RAG Assistant

Chat with your documents. Upload PDFs, Office files, text or images; they're
parsed with LlamaParse, searched by meaning and by keyword in Qdrant, and
answered by Groq-hosted models with numbered citations.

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

**After an upload:** the chat shows a two-sentence summary and three questions to
start with, in the document's language. A small model writes them
(`SUMMARY_MODEL`), at most 40 times a day for the whole app, so most of the free
allowance stays available for questions. The same file is never summarized twice.
When the allowance runs out, uploads work as before, without a summary.

**Stop:** a long answer can be stopped while it's being written. The part already
written stays, the model stops working, and only that part counts as usage.

**Citations:** click a citation to open the PDF page it came from, with the
passage highlighted. Scanned pages have no text to search, so they use the
positions LlamaParse reports. Other file types show the excerpt as text.

**Comparing:** ask "What changed between these two contracts?" or press the
compare button and pick two documents. The answer is a table with a citation for
each side. The app reads both documents in full and finds the differences itself,
without a model: text that's the same in both is dropped, and only the rest is
sent to be summarized, so nothing is missed because a search didn't find it and
a comparison costs about as much as a normal question. If two documents differ in
more places than fit (`COMPARE_MAX_CHARS`), the answer says how much it covers.

**Search:** every question is searched two ways and the results are merged. One
search compares meaning, with a multilingual model (`multilingual-e5-small`), so
a German question can find an English passage. The other matches the words
themselves, for names, codes and exact numbers. On Qdrant Cloud the model runs on
Qdrant's side for free, which keeps the API small; anywhere else it runs locally
(`EMBED_PROVIDER`).

**Model switching:** Groq limits each model separately. When the chosen model is
busy, down or out of its daily limit, the question goes to the next one in
`FALLBACK_MODELS`, and a line under the answer says which model wrote it. The busy
model is skipped until Groq says it's free again. If none can answer, the message
says how long to wait. Comparisons never switch to GPT-OSS 20B, which is less exact
with figures.

- **Backend:** FastAPI (`backend/`)
- **Frontend:** Next.js + React + Tailwind (`frontend/`)
- **Vector DB:** Qdrant (server, Qdrant Cloud, or embedded)

## How it works

```
Browser ──▶ POST /api/session        device id + signed token (stored in localStorage)
        ──▶ POST /api/upload         validate, save, return job id (202)
              └─ background job      LlamaParse pages + figures → vision descriptions
                                     → markdown chunking → meaning + keyword vectors → Qdrant (payload: device_id, kb_doc_id)
                                     → short summary + suggested questions
        ──▶ GET  /api/upload/{id}    poll job status
        ──▶ POST /api/chat/stream    (or /api/chat) retrieve top-k chunks for this device only
                                     (by meaning and by keyword, merged)
                                     → one Groq call with numbered excerpts + recent history
                                       (another model if the chosen one is busy)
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

### Search quality

```bash
cd backend && python -m evals.run --misses     # downloads the search model once (about 135 MB)
```

It asks 35 questions with known answers about eight German and English documents
(three are real German laws) and checks whether one of the five passages sent to
the language model contains the answer. No API keys are needed. The "before"
column is the previous setup: `bge-small-en-v1.5`, meaning only, longer passages.

| Questions | Before | Now |
|---|---|---|
| German questions, German documents | 3 of 13 | 11 of 13 |
| English questions, English documents | 7 of 8 | 8 of 8 |
| Question and document in different languages | 1 of 7 | 5 of 7 |
| Names, codes and numbers | 4 of 7 | 7 of 7 |
| **All** | **15 of 35** | **31 of 35** |

This measures search, not the wording of the final answer. Four more questions
have no answer in the documents. Search still returns its closest passages for
those, and the prompt tells the model to say the document doesn't cover it.

CI runs the same checks on every push and pull request
(`.github/workflows/ci.yml`).

## Repository layout

```
backend/    FastAPI app: main.py (routes), rag.py (prompting/retrieval),
            fallback.py (model switching), ingest.py (parsing),
            compare.py (differences between two documents), overview.py (upload summaries),
            vision.py (image descriptions), voice.py (speech to text), store.py (Qdrant search),
            embeddings.py (search by meaning), keywords.py (search by words), db.py (Postgres/SQLite),
            pdfs.py (original PDFs), evals/ (search quality test),
            security.py (sessions, limits, uploads)
frontend/   Next.js app: app/page.tsx, components/nexus-dashboard.tsx, components/pdf-viewer.tsx, lib/api.ts,
            lib/passage.ts (finding a passage on a page)
legacy/     The original Streamlit prototype and scripts (not used)
```

Built by Anas.
