from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocessing import build_snippet, preprocess_text


def prepare_tfidf_model(df, text_col="processed_text"):
    vectorizer = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
        use_idf=True,
        smooth_idf=True,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(df[text_col].fillna("").tolist())
    return vectorizer, matrix


def get_candidate_docs(query_tokens, inverted_index, all_doc_ids):
    if not query_tokens:
        return set(all_doc_ids)
    candidate_ids = set()
    for token in query_tokens:
        token = preprocess_text(token)
        if token and token in inverted_index:
            candidate_ids.update(inverted_index[token]["docs"])
    if not candidate_ids:
        return set(all_doc_ids)
    return candidate_ids


def rank_tfidf(query, df, vectorizer, doc_matrix, inverted_index, top_k=10):
    query_terms = [token for token in preprocess_text(query).split() if token]
    if not query_terms:
        return []
    raw_terms = [token for token in str(query).split() if len(token) > 2]
    all_ids = set(df["doc_id"].astype(str))
    candidate_ids = get_candidate_docs(query_terms, inverted_index, all_ids)
    candidate_idx = [idx for idx, doc_id in enumerate(df["doc_id"].astype(str)) if doc_id in candidate_ids]
    query_vector = vectorizer.transform([preprocess_text(query)])
    similarities = cosine_similarity(query_vector, doc_matrix[candidate_idx])[0]

    ranked_docs = []
    for position, idx in enumerate(candidate_idx):
        doc = df.iloc[idx]
        ranked_docs.append({
            "doc_id": str(doc["doc_id"]),
            "title": str(doc["title"]),
            "url": str(doc["url"]),
            "score": float(similarities[position]),
            "snippet": build_snippet(doc.get("content", ""), raw_terms + query_terms),
            "method": "tfidf",
        })
    ranked_docs.sort(key=lambda item: item["score"], reverse=True)
    return ranked_docs[:top_k]
