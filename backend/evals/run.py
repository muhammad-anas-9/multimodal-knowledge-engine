"""Search quality test: does the app find the passage that holds the answer?

    cd backend && python -m evals.run            # add --misses to list what wasn't found

It indexes evals/documents through the app's own code, asks every question in
evals/questions.json, and checks whether a retrieved passage contains the known
answer. No language model is called, so it's free and gives the same result
every time. The first run downloads the search model.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
# Never touch real data or accounts, whatever backend/.env says.
os.environ.update(
    QDRANT_URL=":memory:",
    EMBED_PROVIDER="local",
    DATABASE_URL="",
    APP_DB_PATH=":memory:",
    GROQ_API_KEY="unused",
    LLAMA_CLOUD_API_KEY="unused",
)

import main  # noqa: E402
import rag  # noqa: E402
import store  # noqa: E402

LABELS = {
    "german": "German questions, German documents",
    "english": "English questions, English documents",
    "cross": "Question and document in different languages",
    "exact": "Names, codes and numbers",
}


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _passages(device_id: str, question: str) -> list:
    return rag.select_nodes(main._retrieve(device_id, question), question)


def evaluate() -> dict:
    main.embedder = main.embeddings.load()
    store.ensure_collection(main.qdrant_client, main.qdrant_mode)
    device_id = str(uuid.uuid4())
    chunks = 0
    for path in sorted((HERE / "documents").glob("*.md")):
        document = main.LlamaDocument(text=path.read_text(encoding="utf-8"))
        chunks += main._index_documents(device_id, path.stem, path.name, [document])

    results, empty, seconds = [], [], []
    for item in json.loads((HERE / "questions.json").read_text(encoding="utf-8")):
        started = time.perf_counter()
        texts = [_flat(n.node.get_content()) for n in _passages(device_id, item["question"])]
        seconds.append(time.perf_counter() - started)
        if "answer" not in item:
            empty.append(not texts)
            continue
        rank = next((i for i, text in enumerate(texts, start=1) if _flat(item["answer"]) in text), None)
        results.append({**item, "rank": rank, "chars": sum(map(len, texts))})
    return {"chunks": chunks, "results": results, "empty": empty, "ms": 1000 * sorted(seconds)[len(seconds) // 2]}


def _row(label: str, items: list[dict]) -> str:
    found = sum(1 for r in items if r["rank"])
    first = sum(1 for r in items if r["rank"] == 1)
    return f"| {label} | {found}/{len(items)} | {first}/{len(items)} |"


def report(outcome: dict, misses: bool = False) -> None:
    results = outcome["results"]
    print("| Questions | Answer found | Found as first result |")
    print("|---|---|---|")
    for group, label in LABELS.items():
        print(_row(label, [r for r in results if r["group"] == group]))
    print(_row("**All**", results))
    print()
    print(f"Unanswerable questions with nothing retrieved: {sum(outcome['empty'])}/{len(outcome['empty'])}")
    print(f"Text sent to the model per question: {sum(r['chars'] for r in results) // len(results)} characters")
    print(f"Passages indexed: {outcome['chunks']}. Median search time: {outcome['ms']:.0f} ms")
    if misses:
        for r in results:
            if not r["rank"]:
                print(f"  not found ({r['group']}): {r['question']}")


if __name__ == "__main__":
    report(evaluate(), misses="--misses" in sys.argv)
