from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "TUGAS3_NAWAF_433.ipynb"


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def main():
    nb = nbf.v4.new_notebook()
    cells = [
        md("""
# Tugas 3 Temu Kembali Informasi
## Modern Information Retrieval: Semantic Search dan Hybrid Search (BM25 + RRF)

Notebook ini berisi implementasi lengkap Tugas 3 yang melanjutkan koleksi dokumen hasil crawling Tugas 1 dan metode klasik Tugas 2. Seluruh metode diuji menggunakan dataset, daftar query, dan ground truth yang sama agar perbandingan berjalan adil.
"""),
        md("## 1. Pemeriksaan Pustaka dan Lingkungan"),
        code("""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sentence_transformers
import sklearn
import torch
import transformers
from sklearn.decomposition import PCA

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import average_precision, evaluate_ranking, reciprocal_rank
from src.search_engine import SearchEngine

env_info = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "sentence_transformers": sentence_transformers.__version__,
    "transformers": transformers.__version__,
    "sklearn": sklearn.__version__,
    "pandas": pd.__version__,
    "numpy": np.__version__,
}
print(json.dumps(env_info, indent=2))
"""),
        md("## 2. Persiapan dan Eksplorasi Dataset Tugas 1"),
        code("""
raw_df = pd.read_csv(ROOT / "data" / "dataset_crawling_ir.csv")
print("Ukuran dataset mentah:", raw_df.shape)
print("Kolom:", list(raw_df.columns))
print("\\nJumlah nilai kosong per kolom:")
print(raw_df.isnull().sum())
print("\\nJumlah doc_id duplikat:", raw_df["doc_id"].duplicated().sum())
print("Jumlah content duplikat:", raw_df["content"].duplicated().sum())
print("Jumlah content kosong:", (raw_df["content"].fillna("").str.strip() == "").sum())
print("Sumber dokumen:", raw_df["source"].value_counts().to_dict())
raw_df[["doc_id", "title", "url", "source"]].head(5)
"""),
        md("""
Seluruh 144 dokumen memiliki `doc_id` unik, tidak ada nilai kosong, dan tidak ada duplikasi konten. Jumlah ini telah memenuhi ketentuan minimal 100 dokumen dari Tugas 1. Selanjutnya dilakukan prapemrosesan untuk metode klasik serta penggabungan `title` dan `content` sebagai input embedding.
"""),
        code("""
engine = SearchEngine(ROOT)
df = engine.collection

char_lens = df["content"].str.len()
word_lens = df["content"].str.split().str.len()
summary_stats = pd.DataFrame({
    "Metrik": ["Minimum", "Rata-rata", "Median", "Maksimum"],
    "Jumlah Karakter": [char_lens.min(), round(char_lens.mean(), 2), char_lens.median(), char_lens.max()],
    "Jumlah Kata": [word_lens.min(), round(word_lens.mean(), 2), word_lens.median(), word_lens.max()],
})
print("Jumlah dokumen bersih:", len(df))
print("Ukuran kosakata inverted index:", len(engine.inverted_index))
print("Dokumen dengan panjang lebih dari 128 kata:", (word_lens > 128).sum())
summary_stats
"""),
        code("""
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].hist(char_lens, bins=22, color="#2563eb", alpha=0.85, edgecolor="white")
axes[0].axvline(char_lens.mean(), color="#b45309", linestyle="--", label=f"Rata-rata: {char_lens.mean():.0f}")
axes[0].set_title("Distribusi Panjang Karakter Dokumen")
axes[0].set_xlabel("Jumlah Karakter")
axes[0].set_ylabel("Jumlah Dokumen")
axes[0].legend()

axes[1].hist(word_lens, bins=22, color="#0f766e", alpha=0.85, edgecolor="white")
axes[1].axvline(128, color="#dc2626", linestyle="-.", label="Batas token model (128)")
axes[1].set_title("Distribusi Panjang Kata Dokumen")
axes[1].set_xlabel("Jumlah Kata")
axes[1].set_ylabel("Jumlah Dokumen")
axes[1].legend()

plt.tight_layout()
plt.show()
"""),
        md("""
## 3. Membangun Semantic Search Berbasis Sentence Transformers

Model yang dipilih adalah `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` dengan alasan:
1. Mendukung Bahasa Indonesia dan multibahasa secara langsung.
2. Menghasilkan vektor berdimensi 384 yang ringan dan cepat dihitung dengan cosine similarity.
3. Cocok untuk mencari kedekatan representasi vektor pada query parafrase maupun kalimat pendek.

Perlu dicatat bahwa sistem tidak memahami makna seperti manusia, melainkan menghitung kedekatan geometris antar vektor representasi teks.
"""),
        code("""
meta = engine.embedding_metadata
print(json.dumps({k: v for k, v in meta.items() if k != "doc_ids"}, indent=2))
print("Bentuk matriks embedding dokumen:", engine.doc_embeddings.shape)
print("Contoh norma L2 lima dokumen pertama:", np.linalg.norm(engine.doc_embeddings[:5], axis=1).round(6))
"""),
        md("## 4. Contoh Hasil Semantic Search (Top-5)"),
        code("""
sample_query = "pesawat luar angkasa dan penelitian antariksa"
sem_results = engine.search(sample_query, method="semantic", top_k=5)
pd.DataFrame([
    {
        "rank": i,
        "doc_id": r["doc_id"],
        "title": r["title"],
        "cosine_score": round(r["score"], 4),
        "snippet": r["snippet"][:140] + ("..." if len(r["snippet"]) > 140 else ""),
    }
    for i, r in enumerate(sem_results, start=1)
])
"""),
        md("""
## 5. Daftar Query dan Ground Truth

Evaluasi dilakukan menggunakan 15 query dengan ground truth yang sama untuk seluruh metode. Sepuluh query pertama (`Q1` sampai `Q10`) merupakan query asli dari Tugas 2, sedangkan lima query berikutnya (`Q11` sampai `Q15`) merupakan query parafrase atau konseptual untuk menguji perbedaan metode leksikal dan semantik.
"""),
        code("""
queries_df = pd.read_csv(ROOT / "evaluation" / "queries_t3.csv")
queries_df[["query_id", "query", "relevant_doc_ids", "query_type"]]
"""),
        md("## 6. Perbandingan Hasil Top-5 Antar Metode (TF-IDF, BM25, Semantic, Hybrid RRF)"),
        code("""
methods = ["tfidf", "bm25", "semantic", "hybrid"]
comparison_qids = ["Q1", "Q11", "Q12", "Q14", "Q15"]

for qid in comparison_qids:
    qrow = queries_df[queries_df["query_id"] == qid].iloc[0]
    query_text = qrow["query"]
    relevant_set = set(x.strip() for x in qrow["relevant_doc_ids"].split(","))
    print("=" * 90)
    print(f"{qid} ({qrow['query_type']}): {query_text}")
    print(f"Ground truth: {sorted(relevant_set)}")
    for m in methods:
        res = engine.search(query_text, method=m, top_k=5)
        formatted = [
            f"{i}. {r['doc_id']} ({r['score']:.4f}){'*' if r['doc_id'] in relevant_set else ''} - {r['title'][:42]}"
            for i, r in enumerate(res, start=1)
        ]
        print(f"  [{m.upper()}] " + " | ".join(formatted))
"""),
        md("""
## 7. Evaluasi Kuantitatif (K=5 dan K=10)

Metrik evaluasi yang dihitung meliputi `Precision@K`, `Recall@K`, `F1@K`, `MRR@K`, dan `MAP@K` untuk `K=5` dan `K=10`, serta nilai `MRR` dan `MAP` pada seluruh peringkat 144 dokumen. Seluruh metode menggunakan koleksi dokumen, query, dan ground truth yang sama.
"""),
        code("""
records = []
n_docs = len(df)
for row in queries_df.itertuples():
    relevant = [item.strip() for item in str(row.relevant_doc_ids).split(",") if item.strip()]
    for m in methods:
        full_results = engine.search(row.query, method=m, top_k=n_docs)
        retrieved_ids = [item["doc_id"] for item in full_results]
        m5 = evaluate_ranking(retrieved_ids, relevant, k=5)
        m10 = evaluate_ranking(retrieved_ids, relevant, k=10)
        rec = {
            "query_id": row.query_id,
            "query": row.query,
            "query_type": row.query_type,
            "method": m,
            "mrr_full": reciprocal_rank(retrieved_ids, relevant, k=None),
            "map_full": average_precision(retrieved_ids, relevant, k=None),
        }
        rec.update(m5)
        rec.update(m10)
        records.append(rec)

eval_df = pd.DataFrame(records)
metric_cols = [
    "precision@5", "recall@5", "f1@5", "mrr@5", "map@5",
    "precision@10", "recall@10", "f1@10", "mrr@10", "map@10",
    "mrr_full", "map_full",
]
summary_all = eval_df.groupby("method")[metric_cols].mean().reindex(methods)
summary_all.round(4)
"""),
        md("### 7.1 Evaluasi Berdasarkan Kelompok Query"),
        code("""
summary_t2 = eval_df[eval_df["query_type"] == "tugas2_original"].groupby("method")[["precision@5", "recall@5", "mrr@5", "map@5", "recall@10", "map@10"]].mean().reindex(methods)
summary_sem = eval_df[eval_df["query_type"] == "semantik_parafrase"].groupby("method")[["precision@5", "recall@5", "mrr@5", "map@5", "recall@10", "map@10"]].mean().reindex(methods)

print("10 Query Asli Tugas 2:")
print(summary_t2.round(4).to_string())
print("\\n5 Query Semantik Parafrase:")
print(summary_sem.round(4).to_string())
"""),
        md("### 7.2 Visualisasi Perbandingan Metrik dan Peta Embedding"),
        code("""
x = np.arange(4)
w = 0.19
colors = {"tfidf": "#64748b", "bm25": "#0f766e", "semantic": "#2563eb", "hybrid": "#b45309"}
metric_k5 = ["precision@5", "recall@5", "mrr@5", "map@5"]
metric_labels = ["Precision@5", "Recall@5", "MRR@5", "MAP@5"]

fig, ax = plt.subplots(figsize=(9.5, 4.3))
for i, m in enumerate(methods):
    vals = [summary_all.loc[m, col] for col in metric_k5]
    bars = ax.bar(x + (i - 1.5) * w, vals, w, label=m.upper(), color=colors[m])
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=7.5)
ax.set_xticks(x)
ax.set_xticklabels(metric_labels, fontweight="bold")
ax.set_ylim(0, 1.08)
ax.set_ylabel("Nilai Metrik")
ax.set_title("Perbandingan Metrik Evaluasi K=5 (15 Query)")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
plt.tight_layout()
plt.show()
"""),
        code("""
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(engine.doc_embeddings)
var = pca.explained_variance_ratio_ * 100

fig, ax = plt.subplots(figsize=(8.8, 4.8))
ax.scatter(coords[:, 0], coords[:, 1], s=30, color="#64748b", alpha=0.65, label="144 Dokumen")
ax.set_xlabel(f"PC 1 ({var[0]:.1f}% variansi)")
ax.set_ylabel(f"PC 2 ({var[1]:.1f}% variansi)")
ax.set_title("Proyeksi PCA 2D Embedding Dokumen")
ax.legend()
plt.tight_layout()
plt.show()
"""),
        md("""
## 8. Fungsi Pencarian Interaktif Sederhana

Fungsi di bawah ini dapat dipanggil ulang dengan query bebas untuk melihat hasil Top-5 beserta skor dan cuplikan teks dari metode yang dipilih (`semantic`, `hybrid`, `bm25`, atau `tfidf`).
"""),
        code("""
def jalankan_pencarian(query, method="hybrid", top_k=5):
    hasil = engine.search(query=query, method=method, top_k=top_k)
    return pd.DataFrame([
        {
            "peringkat": idx,
            "doc_id": item["doc_id"],
            "judul": item["title"],
            "skor": round(item["score"], 5),
            "snippet": item["snippet"][:160] + ("..." if len(item["snippet"]) > 160 else ""),
        }
        for idx, item in enumerate(hasil, start=1)
    ])

jalankan_pencarian("mengolah dan mengawetkan hasil pertanian menjadi bahan konsumsi", method="hybrid", top_k=5)
"""),
    ]
    nb.cells = cells
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nbf.write(nb, NB_PATH)
    print(f"Notebook written to {NB_PATH}")


if __name__ == "__main__":
    main()
