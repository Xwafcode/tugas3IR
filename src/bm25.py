import math
from typing import Dict, List

from .preprocessing import build_snippet, preprocess_text


def compute_idf(term: str, inverted_index: Dict, n_docs: int) -> float:
    df = len(inverted_index.get(term, {}).get("docs", []))
    if df == 0:
        return 0.0
    return math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)


def build_term_frequency(doc_tokens: List[str]) -> Dict[str, int]:
    counts = {}
    for token in doc_tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


def rank_bm25(query: str, df, inverted_index, doc_tokens_by_id, top_k=10, k1=1.2, b=0.75):
    query_terms = [token for token in preprocess_text(query).split() if token]
    if not query_terms:
        return []
    raw_terms = [token for token in str(query).split() if len(token) > 2]
    n_docs = len(df)
    avg_doc_len = sum(len(tokens) for tokens in doc_tokens_by_id.values()) / max(1, n_docs)
    doc_lookup = {str(row["doc_id"]): row for row in df.to_dict("records")}

    scores = {}
    for doc_id, tokens in doc_tokens_by_id.items():
        doc_len = len(tokens)
        doc_tf = build_term_frequency(tokens)
        score = 0.0
        for term in query_terms:
            if term not in doc_tf:
                continue
            tf = doc_tf[term]
            idf = compute_idf(term, inverted_index, n_docs)
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * (doc_len / avg_doc_len if avg_doc_len else 0))
            score += idf * (numerator / denominator)
        scores[doc_id] = score

    ranked_docs = []
    for doc_id, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
        doc = doc_lookup[str(doc_id)]
        ranked_docs.append({
            "doc_id": str(doc["doc_id"]),
            "title": str(doc["title"]),
            "url": str(doc["url"]),
            "score": float(score),
            "snippet": build_snippet(doc.get("content", ""), raw_terms + query_terms),
            "method": "bm25",
        })
    return ranked_docs[:top_k]
