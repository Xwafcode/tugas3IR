from .bm25 import rank_bm25
from .semantic_search import rank_semantic


def rank_hybrid_rrf(query, df, inverted_index, doc_tokens_by_id, model, doc_embeddings, top_k=10, rrf_k=60, k1=1.2, b=0.75):
    query = str(query).strip()
    if not query:
        return []
    n_docs = len(df)
    bm25_all = rank_bm25(query, df, inverted_index, doc_tokens_by_id, top_k=n_docs, k1=k1, b=b)
    sem_all = rank_semantic(query, df, model, doc_embeddings, top_k=n_docs)

    bm25_rank = {item["doc_id"]: rank for rank, item in enumerate(bm25_all, start=1)}
    bm25_score = {item["doc_id"]: item["score"] for item in bm25_all}
    sem_rank = {item["doc_id"]: rank for rank, item in enumerate(sem_all, start=1)}
    sem_score = {item["doc_id"]: item["score"] for item in sem_all}
    item_lookup = {item["doc_id"]: item for item in sem_all}
    for item in bm25_all:
        item_lookup.setdefault(item["doc_id"], item)

    combined = []
    for doc_id, base in item_lookup.items():
        r_bm25 = bm25_rank.get(doc_id)
        r_sem = sem_rank.get(doc_id)
        rrf_score = 0.0
        if r_bm25 is not None:
            rrf_score += 1.0 / (rrf_k + r_bm25)
        if r_sem is not None:
            rrf_score += 1.0 / (rrf_k + r_sem)
        combined.append({
            "doc_id": doc_id,
            "title": base["title"],
            "url": base["url"],
            "score": float(rrf_score),
            "snippet": base["snippet"],
            "method": "hybrid",
            "bm25_rank": r_bm25,
            "bm25_score": float(bm25_score.get(doc_id, 0.0)),
            "semantic_rank": r_sem,
            "semantic_score": float(sem_score.get(doc_id, 0.0)),
        })

    combined.sort(key=lambda item: (item["score"], item["semantic_score"], item["bm25_score"]), reverse=True)
    return combined[:top_k]
