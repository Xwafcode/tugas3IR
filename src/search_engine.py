from pathlib import Path

import pandas as pd

from .bm25 import rank_bm25
from .hybrid_search import rank_hybrid_rrf
from .indexing import build_inverted_index, load_inverted_index, save_inverted_index
from .preprocessing import preprocess_dataframe
from .semantic_search import DEFAULT_MODEL_NAME, build_or_load_embeddings, load_embedding_model, rank_semantic
from .tfidf_retrieval import prepare_tfidf_model, rank_tfidf


class SearchEngine:
    def __init__(self, root_dir=None, model_name=DEFAULT_MODEL_NAME, rrf_k=60):
        if root_dir is None:
            root_dir = Path(__file__).resolve().parent.parent
        self.root_dir = Path(root_dir)
        self.data_dir = self.root_dir / "data"
        self.index_dir = self.root_dir / "index"
        self.dataset_path = self.data_dir / "dataset_crawling_ir.csv"
        self.preprocessed_path = self.data_dir / "dataset_preprocessed.csv"
        self.index_path = self.index_dir / "inverted_index.json"
        self.embeddings_path = self.data_dir / "doc_embeddings.npy"
        self.metadata_path = self.data_dir / "embedding_metadata.json"
        self.model_name = model_name
        self.rrf_k = rrf_k

        self.collection = self._load_or_build_collection()
        self.inverted_index = self._load_or_build_index()
        self.vectorizer, self.doc_matrix = prepare_tfidf_model(self.collection)
        self.doc_tokens_by_id = self._build_term_dictionary()
        self.model = load_embedding_model(self.model_name)
        self.doc_embeddings, self.embedding_metadata = build_or_load_embeddings(
            self.collection,
            self.model,
            self.embeddings_path,
            self.metadata_path,
            model_name=self.model_name,
        )

    def _load_or_build_collection(self):
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.dataset_path}")
        raw_df = pd.read_csv(self.dataset_path)
        df = preprocess_dataframe(raw_df)
        df.to_csv(self.preprocessed_path, index=False)
        return df

    def _load_or_build_index(self):
        if self.index_path.exists() and self.preprocessed_path.exists():
            if self.index_path.stat().st_mtime >= self.preprocessed_path.stat().st_mtime:
                return load_inverted_index(self.index_path)
        index = build_inverted_index(self.collection)
        save_inverted_index(index, self.index_path)
        return index

    def _build_term_dictionary(self):
        doc_tokens_by_id = {}
        for record in self.collection.to_dict("records"):
            tokens = [token for token in str(record.get("processed_text", "")).split() if token]
            doc_tokens_by_id[str(record["doc_id"])] = tokens
        return doc_tokens_by_id

    def search(self, query, method="semantic", top_k=5):
        if not query or not str(query).strip():
            return []
        key = method.lower()
        if key in {"tfidf", "vsm", "tf-idf", "cosine"}:
            return rank_tfidf(
                query=query,
                df=self.collection,
                vectorizer=self.vectorizer,
                doc_matrix=self.doc_matrix,
                inverted_index=self.inverted_index,
                top_k=top_k,
            )
        if key in {"bm25", "bm-25"}:
            return rank_bm25(
                query=query,
                df=self.collection,
                inverted_index=self.inverted_index,
                doc_tokens_by_id=self.doc_tokens_by_id,
                top_k=top_k,
            )
        if key in {"hybrid", "rrf", "hybrid_rrf"}:
            return rank_hybrid_rrf(
                query=query,
                df=self.collection,
                inverted_index=self.inverted_index,
                doc_tokens_by_id=self.doc_tokens_by_id,
                model=self.model,
                doc_embeddings=self.doc_embeddings,
                top_k=top_k,
                rrf_k=self.rrf_k,
            )
        return rank_semantic(
            query=query,
            df=self.collection,
            model=self.model,
            doc_embeddings=self.doc_embeddings,
            top_k=top_k,
        )
