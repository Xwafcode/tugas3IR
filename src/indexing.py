import json
from collections import defaultdict
from pathlib import Path


def build_inverted_index(df):
    index = defaultdict(lambda: {"df": 0, "docs": [], "tf": {}})
    for record in df.to_dict("records"):
        doc_id = str(record["doc_id"])
        terms = [token for token in str(record.get("processed_text", "")).split() if token]
        term_counts = {}
        for term in terms:
            term_counts[term] = term_counts.get(term, 0) + 1
        for term, freq in term_counts.items():
            entry = index[term]
            if doc_id not in entry["tf"]:
                entry["docs"].append(doc_id)
                entry["df"] += 1
            entry["tf"][doc_id] = freq
    return dict(index)


def save_inverted_index(index, output_path):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as file:
        json.dump(index, file, ensure_ascii=False, indent=2)


def load_inverted_index(index_path):
    with open(index_path, "r", encoding="utf-8") as file:
        return json.load(file)
