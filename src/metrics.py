def precision_at_k(retrieved_ids, relevant_ids, k):
    top = retrieved_ids[:k]
    relevant = set(relevant_ids)
    hits = sum(1 for doc_id in top if doc_id in relevant)
    return hits / max(1, k)


def recall_at_k(retrieved_ids, relevant_ids, k):
    top = set(retrieved_ids[:k])
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    return len(top & relevant) / len(relevant)


def f1_at_k(precision, recall):
    if precision + recall == 0:
        return 0.0
    return (2.0 * precision * recall) / (precision + recall)


def reciprocal_rank(retrieved_ids, relevant_ids, k=None):
    target = retrieved_ids[:k] if k is not None else retrieved_ids
    relevant = set(relevant_ids)
    for idx, doc_id in enumerate(target, start=1):
        if doc_id in relevant:
            return 1.0 / idx
    return 0.0


def average_precision(retrieved_ids, relevant_ids, k=None):
    target = retrieved_ids[:k] if k is not None else retrieved_ids
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    hits = 0
    sum_precision = 0.0
    for idx, doc_id in enumerate(target, start=1):
        if doc_id in relevant:
            hits += 1
            sum_precision += hits / idx
    return sum_precision / len(relevant)


def evaluate_ranking(retrieved_ids, relevant_ids, k=5):
    p = precision_at_k(retrieved_ids, relevant_ids, k)
    r = recall_at_k(retrieved_ids, relevant_ids, k)
    f1 = f1_at_k(p, r)
    rr = reciprocal_rank(retrieved_ids, relevant_ids, k=k)
    ap = average_precision(retrieved_ids, relevant_ids, k=k)
    return {
        f"precision@{k}": p,
        f"recall@{k}": r,
        f"f1@{k}": f1,
        f"mrr@{k}": rr,
        f"map@{k}": ap,
    }
