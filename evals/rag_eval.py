"""RAG retrieval benchmark: hit@1, hit@4 and MRR over evals/rag/fixtures.

Indexes the fixtures into a temporary database with the chosen embedder and checks
whether each question's expected source file is retrieved.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import yaml

from jarvis.core.config import EmbedderConfig, RagConfig
from jarvis.rag.service import RagService

RAG_EVAL_DIR = Path(__file__).resolve().parent / "rag"


def run_rag_eval(
    embedder: str = "hash",
    *,
    model: str = "bge-m3",
    base_url: str = "http://127.0.0.1:11434",
    k: int = 4,
    questions_file: Path | None = None,
    fixtures_dir: Path | None = None,
) -> dict[str, Any]:
    fixtures = (fixtures_dir or RAG_EVAL_DIR / "fixtures").resolve()
    questions = yaml.safe_load((questions_file or RAG_EVAL_DIR / "questions.yaml").read_text(encoding="utf-8"))["questions"]

    with tempfile.TemporaryDirectory() as tmp:
        cfg = RagConfig(
            db_path=str(Path(tmp) / "rag_eval.db"),
            sources=[str(fixtures)],
            embedder=EmbedderConfig(provider=embedder, model=model, base_url=base_url),
        )
        service = RagService(cfg, allowed_roots=[fixtures])
        try:
            report = service.index()
            rows = []
            for q in questions:
                sources = [r["source"] for r in service.search(q["question"], k=k)]
                rank = sources.index(q["expected_source"]) + 1 if q["expected_source"] in sources else None
                rows.append({"question": q["question"], "expected": q["expected_source"], "retrieved": sources, "rank": rank})
        finally:
            service.close()

    n = len(rows)
    return {
        "embedder": service.embedder_name,
        "vector_backend": "sqlite-vec" if service.store.vec_enabled else "numpy",
        "files_indexed": report.indexed,
        "chunks": report.chunks,
        "questions": n,
        "hit@1": round(sum(1 for r in rows if r["rank"] == 1) / n, 3),
        f"hit@{k}": round(sum(1 for r in rows if r["rank"] is not None) / n, 3),
        "mrr": round(sum(1.0 / r["rank"] for r in rows if r["rank"]) / n, 3),
        "rows": rows,
    }


def print_rag_report(res: dict[str, Any]) -> None:
    print("=" * 65)
    print("       ORVIS RAG RETRIEVAL EVALUATION")
    print("=" * 65)
    print(f" Embedder:        {res['embedder']}  (vector search: {res['vector_backend']})")
    print(f" Indexed:         {res['files_indexed']} files, {res['chunks']} chunks")
    print(f" Questions:       {res['questions']}")
    metric_keys = [key for key in res if key.startswith("hit@")]
    for key in metric_keys:
        print(f" {key + ':':<16} {res[key]}")
    print(f" MRR:             {res['mrr']}")
    print("-" * 65)
    for r in res["rows"]:
        mark = "ok " if r["rank"] == 1 else ("~  " if r["rank"] else "MISS")
        print(f" [{mark}] rank={r['rank']}  {r['question']}  -> expected {r['expected']}")
    print("=" * 65)
