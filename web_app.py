import json
import sys
import time
from pathlib import Path

import pandas as pd
import uvicorn
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.search_engine import SearchEngine

STATIC_DIR = ROOT / "static"
OUTPUTS_DIR = ROOT / "outputs"
EVAL_DIR = ROOT / "evaluation"

app = FastAPI(title="SciSeek TKI Tugas 3")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_engine = None


def get_engine() -> SearchEngine:
    global _engine
    if _engine is None:
        _engine = SearchEngine(ROOT)
    return _engine


@app.on_event("startup")
def warm_up():
    get_engine()


@app.get("/")
def serve_home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/meta")
def api_meta():
    engine = get_engine()
    meta = engine.embedding_metadata
    stats_path = OUTPUTS_DIR / "dataset_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    queries_path = EVAL_DIR / "queries_t3.csv"
    sample_queries = []
    if queries_path.exists():
        qdf = pd.read_csv(queries_path)
        wanted = [
            ("Q11", "Antariksa"),
            ("Q12", "Etika Mesin"),
            ("Q14", "Riset Pelajar"),
            ("Q15", "Teknologi Pangan"),
            ("Q1", "Sains Indonesia"),
            ("Q2", "Kampus Bandung"),
            ("Q5", "Universitas Wuhan"),
        ]
        lookup = {str(r.query_id): r for r in qdf.itertuples()}
        for qid, label in wanted:
            if qid in lookup:
                row = lookup[qid]
                sample_queries.append({
                    "id": qid,
                    "label": label,
                    "query": str(row.query),
                    "type": str(row.query_type),
                    "relevant_doc_ids": [x.strip() for x in str(row.relevant_doc_ids).split(",") if x.strip()],
                })
    return {
        "num_docs": len(engine.collection),
        "vocab_size": stats.get("vocab_size_inverted_index", len(engine.inverted_index)),
        "docs_over_128_words": stats.get("docs_over_128_words", 0),
        "model_name": meta.get("model_name", ""),
        "embedding_dim": meta.get("embedding_dim", 384),
        "max_seq_length": meta.get("max_seq_length", 128),
        "device": meta.get("device", "cpu"),
        "rrf_k": engine.rrf_k,
        "bm25_k1": 1.2,
        "bm25_b": 0.75,
        "sample_queries": sample_queries,
    }


@app.get("/api/search")
def api_search(
    q: str = Query(..., min_length=1, max_length=300),
    method: str = Query("semantic"),
    top_k: int = Query(5, ge=1, le=20),
):
    query = q.strip()
    if not query:
        return JSONResponse({"error": "Kata kunci pencarian tidak boleh kosong."}, status_code=400)
    engine = get_engine()
    allowed = {"semantic", "hybrid", "bm25", "tfidf"}
    chosen = method.lower() if method.lower() in allowed else "semantic"
    t0 = time.perf_counter()
    results = engine.search(query=query, method=chosen, top_k=top_k)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    max_score = max((r["score"] for r in results), default=1.0) or 1.0
    for item in results:
        if chosen == "semantic" or chosen == "tfidf":
            item["norm_score"] = max(0.0, min(1.0, float(item["score"])))
        else:
            item["norm_score"] = max(0.0, min(1.0, float(item["score"]) / max_score))

    return {
        "query": query,
        "method": chosen,
        "top_k": top_k,
        "latency_ms": latency_ms,
        "count": len(results),
        "results": results,
    }


@app.get("/api/compare")
def api_compare(
    q: str = Query(..., min_length=1, max_length=300),
    top_k: int = Query(5, ge=1, le=10),
):
    query = q.strip()
    if not query:
        return JSONResponse({"error": "Kata kunci pencarian tidak boleh kosong."}, status_code=400)
    engine = get_engine()
    methods = ["semantic", "hybrid", "bm25", "tfidf"]
    t0 = time.perf_counter()
    by_method = {}
    doc_counts = {}
    for m in methods:
        items = engine.search(query=query, method=m, top_k=top_k)
        max_score = max((r["score"] for r in items), default=1.0) or 1.0
        for item in items:
            if m in {"semantic", "tfidf"}:
                item["norm_score"] = max(0.0, min(1.0, float(item["score"])))
            else:
                item["norm_score"] = max(0.0, min(1.0, float(item["score"]) / max_score))
            did = item["doc_id"]
            doc_counts[did] = doc_counts.get(did, 0) + 1
        by_method[m] = items
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "query": query,
        "top_k": top_k,
        "latency_ms": latency_ms,
        "overlap_counts": doc_counts,
        "methods": by_method,
    }


@app.get("/api/eval")
def api_eval():
    def load_summary(filename):
        path = OUTPUTS_DIR / filename
        if not path.exists():
            return []
        df = pd.read_csv(path)
        return df.round(4).to_dict(orient="records")

    per_query = []
    pq_path = OUTPUTS_DIR / "eval_per_query.csv"
    if pq_path.exists():
        pq = pd.read_csv(pq_path)
        piv = pq.pivot(index=["query_id", "query", "query_type"], columns="method", values="map@5").reset_index()
        per_query = piv.round(3).to_dict(orient="records")

    return {
        "all": load_summary("eval_summary.csv"),
        "t2": load_summary("eval_summary_t2_subset.csv"),
        "semantic_subset": load_summary("eval_summary_semantic_subset.csv"),
        "per_query_ap5": per_query,
    }


if __name__ == "__main__":
    uvicorn.run("web_app:app", host="127.0.0.1", port=8000, reload=False)
