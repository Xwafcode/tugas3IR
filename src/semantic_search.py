import json
from datetime import datetime
from pathlib import Path

import numpy as np
import sentence_transformers
import torch
import transformers
from sentence_transformers import SentenceTransformer

from .preprocessing import build_snippet

DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_embedding_model(model_name=DEFAULT_MODEL_NAME):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = SentenceTransformer(model_name, device=device, local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name, device=device)
    return model


def build_or_load_embeddings(df, model, embeddings_path, metadata_path, model_name=DEFAULT_MODEL_NAME, batch_size=32, force_rebuild=False):
    emb_path = Path(embeddings_path)
    meta_path = Path(metadata_path)
    texts = df["embedding_text"].fillna("").astype(str).tolist()
    doc_ids = df["doc_id"].astype(str).tolist()

    if not force_rebuild and emb_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        embeddings = np.load(emb_path)
        if (
            meta.get("model_name") == model_name
            and meta.get("doc_ids") == doc_ids
            and embeddings.shape[0] == len(doc_ids)
        ):
            return embeddings, meta

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, embeddings)

    dim = int(model.get_embedding_dimension()) if hasattr(model, "get_embedding_dimension") else int(embeddings.shape[1])
    meta = {
        "model_name": model_name,
        "embedding_dim": dim,
        "max_seq_length": int(model.max_seq_length),
        "num_docs": len(doc_ids),
        "normalized": True,
        "batch_size": batch_size,
        "device": str(model.device),
        "sentence_transformers_version": sentence_transformers.__version__,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "created_at": datetime.now().isoformat(),
        "doc_ids": doc_ids,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return embeddings, meta


def rank_semantic(query, df, model, doc_embeddings, top_k=10):
    query = str(query).strip()
    if not query:
        return []
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)[0]
    similarities = doc_embeddings @ query_embedding
    order = np.argsort(-similarities)
    raw_terms = [token for token in query.split() if len(token) > 2]

    ranked_docs = []
    for idx in order[:top_k]:
        doc = df.iloc[int(idx)]
        ranked_docs.append({
            "doc_id": str(doc["doc_id"]),
            "title": str(doc["title"]),
            "url": str(doc["url"]),
            "score": float(similarities[int(idx)]),
            "snippet": build_snippet(doc.get("content", ""), raw_terms),
            "method": "semantic",
        })
    return ranked_docs
