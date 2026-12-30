import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import average_precision, evaluate_ranking, reciprocal_rank
from src.search_engine import SearchEngine

METHODS = ["tfidf", "bm25", "semantic", "hybrid"]
METHOD_LABELS = {
    "tfidf": "TF-IDF (VSM)",
    "bm25": "BM25",
    "semantic": "Semantic Search",
    "hybrid": "Hybrid (BM25 + Semantic RRF)",
}
METHOD_COLORS = {
    "tfidf": "#64748b",
    "bm25": "#0f766e",
    "semantic": "#2563eb",
    "hybrid": "#b45309",
}


def setup_plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.6,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def save_dataset_length_chart(df, output_path):
    char_lens = df["content"].astype(str).str.len()
    word_lens = df["content"].astype(str).str.split().str.len()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    axes[0].hist(char_lens, bins=22, color="#2563eb", alpha=0.85, edgecolor="white")
    axes[0].axvline(char_lens.mean(), color="#b45309", linestyle="--", linewidth=1.6, label=f"Rata-rata: {char_lens.mean():.0f}")
    axes[0].axvline(char_lens.median(), color="#0f766e", linestyle=":", linewidth=1.6, label=f"Median: {char_lens.median():.0f}")
    axes[0].set_title("Distribusi Panjang Karakter Dokumen", fontsize=11, fontweight="bold", pad=10)
    axes[0].set_xlabel("Jumlah Karakter")
    axes[0].set_ylabel("Jumlah Dokumen")
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.5)

    axes[1].hist(word_lens, bins=22, color="#0f766e", alpha=0.85, edgecolor="white")
    axes[1].axvline(word_lens.mean(), color="#b45309", linestyle="--", linewidth=1.6, label=f"Rata-rata: {word_lens.mean():.0f}")
    axes[1].axvline(128, color="#dc2626", linestyle="-.", linewidth=1.4, label="Batas token model (128)")
    axes[1].set_title("Distribusi Panjang Kata Dokumen", fontsize=11, fontweight="bold", pad=10)
    axes[1].set_xlabel("Jumlah Kata")
    axes[1].set_ylabel("Jumlah Dokumen")
    axes[1].legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.5)

    fig.tight_layout(pad=1.8)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_metric_bar_chart(summary_df, k, output_path):
    metrics = [f"precision@{k}", f"recall@{k}", f"mrr@{k}", f"map@{k}"]
    metric_labels = [f"Precision@{k}", f"Recall@{k}", f"MRR@{k}", f"MAP@{k}"]
    x = np.arange(len(metrics))
    width = 0.19

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    for i, method in enumerate(METHODS):
        vals = [summary_df.loc[method, m] for m in metrics]
        bars = ax.bar(
            x + (i - 1.5) * width,
            vals,
            width,
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
            edgecolor="white",
            linewidth=0.6,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.015,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#1e293b",
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Nilai Metrik", fontsize=10)
    ax.set_title(f"Perbandingan Metrik Evaluasi pada K={k} (15 Query)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False, fontsize=8.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_subset_chart(t2_summary, sem_summary, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True)
    x = np.arange(len(METHODS))
    colors = [METHOD_COLORS[m] for m in METHODS]
    labels = ["TF-IDF", "BM25", "Semantic", "Hybrid\n(RRF)"]

    for ax, sub, title in [
        (axes[0], t2_summary, "10 Query Asli Tugas 2"),
        (axes[1], sem_summary, "5 Query Semantik Parafrase"),
    ]:
        vals_map = [sub.loc[m, "map@5"] for m in METHODS]
        vals_rec = [sub.loc[m, "recall@5"] for m in METHODS]
        w = 0.35
        b1 = ax.bar(x - w / 2, vals_map, w, label="MAP@5", color="#2563eb", edgecolor="white")
        b2 = ax.bar(x + w / 2, vals_rec, w, label="Recall@5", color="#0f766e", edgecolor="white")
        for bar, v in zip(b1, vals_map):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
        for bar, v in zip(b2, vals_rec):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9, fontweight="bold")
        ax.set_ylim(0, 1.12)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Nilai Metrik")
    axes[1].legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.8)
    fig.suptitle("Perbandingan MAP@5 dan Recall@5 Berdasarkan Kelompok Query", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_per_query_heatmap(eval_df, queries_df, output_path):
    pivot = eval_df.pivot(index="query_id", columns="method", values="map@5")
    order_ids = queries_df["query_id"].tolist()
    pivot = pivot.loc[order_ids, METHODS]
    y_labels = [
        f"{r.query_id}: {r.query[:36] + ('...' if len(r.query) > 36 else '')}"
        for r in queries_df.itertuples()
    ]

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(METHODS)))
    ax.set_xticklabels(["TF-IDF\n(VSM)", "BM25", "Semantic\nSearch", "Hybrid\n(RRF)"], fontsize=9.5, fontweight="bold")
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=8.2)
    ax.grid(False)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            text_color = "white" if val >= 0.6 else "#0f172a"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=8, fontweight="bold")

    ax.axhline(9.5, color="#dc2626", linewidth=1.8, linestyle="--")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("Nilai AP@5", fontsize=9)
    ax.set_title("Nilai Average Precision (AP@5) per Query dan Metode", fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_pca_chart(df, embeddings, engine, output_path):
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(embeddings)
    var = pca.explained_variance_ratio_ * 100

    sample_queries = [
        ("Q4: OSN", "olimpiade sains nasional", (12, -16)),
        ("Q11: Antariksa", "pesawat luar angkasa dan penelitian antariksa", (-15, -24)),
        ("Q12: Etika", "aturan moral dan tanggung jawab penggunaan komputer serta mesin", (18, -14)),
        ("Q15: Pangan", "mengolah dan mengawetkan hasil pertanian menjadi bahan konsumsi", (16, 12)),
    ]
    q_embs = engine.model.encode([q[1] for q in sample_queries], convert_to_numpy=True, normalize_embeddings=True)
    q_coords = pca.transform(q_embs)

    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    ax.scatter(coords[:, 0], coords[:, 1], s=32, color="#94a3b8", alpha=0.6, edgecolors="#475569", linewidth=0.4, label="144 Dokumen Wikipedia")

    highlight_ids = {
        "D13": ("D13 (OSN)", (16, 12)),
        "D43": ("D43 (OPSI)", (16, -20)),
        "D33": ("D33 (Wahana)", (-95, -4)),
        "D74": ("D74 (Roket)", (-88, -22)),
        "D120": ("D120 (Etika Komp.)", (-96, -42)),
        "D121": ("D121 (Etika Mesin)", (-52, 42)),
        "D51": ("D51 (Tek. Pangan)", (-88, 28)),
    }
    for idx, row in df.iterrows():
        doc_id = str(row["doc_id"])
        if doc_id in highlight_ids:
            label_text, offset = highlight_ids[doc_id]
            ax.scatter(coords[idx, 0], coords[idx, 1], s=75, color="#0f766e", edgecolors="white", linewidth=1.0, zorder=4)
            ax.annotate(
                label_text,
                (coords[idx, 0], coords[idx, 1]),
                xytext=offset,
                textcoords="offset points",
                fontsize=7.6,
                color="#0f766e",
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#0f766e", lw=0.7, alpha=0.7),
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#99f6e4", alpha=0.9),
            )

    ax.scatter(q_coords[:, 0], q_coords[:, 1], s=130, marker="*", color="#dc2626", edgecolors="white", linewidth=0.6, zorder=5, label="Contoh Vektor Query")
    for (label, _, offset), (qx, qy) in zip(sample_queries, q_coords):
        ax.annotate(
            label,
            (qx, qy),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.8,
            color="#991b1b",
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="#dc2626", lw=0.7, alpha=0.7),
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#fecaca", alpha=0.9),
        )

    ax.set_xlabel(f"Komponen Utama 1 ({var[0]:.1f}% variansi)", fontsize=9.5)
    ax.set_ylabel(f"Komponen Utama 2 ({var[1]:.1f}% variansi)", fontsize=9.5)
    ax.set_title("Proyeksi PCA 2D Embedding Dokumen dan Contoh Query", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    setup_plot_style()
    outputs_dir = ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    engine = SearchEngine(ROOT)
    df = engine.collection
    queries_df = pd.read_csv(ROOT / "evaluation" / "queries_t3.csv")

    char_lens = df["content"].astype(str).str.len()
    word_lens = df["content"].astype(str).str.split().str.len()
    raw_df = pd.read_csv(ROOT / "data" / "dataset_crawling_ir.csv")
    dataset_stats = {
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(df)),
        "columns": list(raw_df.columns),
        "null_counts": {k: int(v) for k, v in raw_df.isnull().sum().items()},
        "duplicate_doc_id": int(raw_df["doc_id"].duplicated().sum()),
        "duplicate_content": int(raw_df["content"].duplicated().sum()),
        "empty_content": int((raw_df["content"].fillna("").str.strip() == "").sum()),
        "unique_sources": raw_df["source"].value_counts().to_dict(),
        "crawl_date_min": str(raw_df["crawl_date"].min()),
        "crawl_date_max": str(raw_df["crawl_date"].max()),
        "char_len_min": int(char_lens.min()),
        "char_len_mean": round(float(char_lens.mean()), 2),
        "char_len_median": float(char_lens.median()),
        "char_len_max": int(char_lens.max()),
        "word_len_min": int(word_lens.min()),
        "word_len_mean": round(float(word_lens.mean()), 2),
        "word_len_median": float(word_lens.median()),
        "word_len_max": int(word_lens.max()),
        "docs_over_128_words": int((word_lens > 128).sum()),
        "vocab_size_inverted_index": int(len(engine.inverted_index)),
        "embedding_shape": list(engine.doc_embeddings.shape),
        "embedding_metadata": engine.embedding_metadata,
    }
    (outputs_dir / "dataset_stats.json").write_text(json.dumps(dataset_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    records = []
    comparison_examples = {}
    n_docs = len(df)

    for row in queries_df.itertuples():
        qid = str(row.query_id)
        query = str(row.query).strip()
        relevant = [item.strip() for item in str(row.relevant_doc_ids).split(",") if item.strip()]
        qtype = str(row.query_type)

        comparison_examples[qid] = {
            "query": query,
            "query_type": qtype,
            "relevant_doc_ids": relevant,
            "criteria": str(row.criteria),
            "results_top5": {},
        }

        for method in METHODS:
            full_results = engine.search(query=query, method=method, top_k=n_docs)
            retrieved_ids = [item["doc_id"] for item in full_results]
            m5 = evaluate_ranking(retrieved_ids, relevant, k=5)
            m10 = evaluate_ranking(retrieved_ids, relevant, k=10)
            rr_full = reciprocal_rank(retrieved_ids, relevant, k=None)
            ap_full = average_precision(retrieved_ids, relevant, k=None)

            record = {
                "query_id": qid,
                "query": query,
                "query_type": qtype,
                "num_relevant": len(relevant),
                "method": method,
                "mrr_full": rr_full,
                "map_full": ap_full,
            }
            record.update(m5)
            record.update(m10)
            records.append(record)

            top5_export = []
            for rank, item in enumerate(full_results[:5], start=1):
                entry = {
                    "rank": rank,
                    "doc_id": item["doc_id"],
                    "title": item["title"],
                    "url": item["url"],
                    "score": round(float(item["score"]), 6),
                    "is_relevant": item["doc_id"] in set(relevant),
                    "snippet": item["snippet"],
                }
                if method == "hybrid":
                    entry["bm25_rank"] = item["bm25_rank"]
                    entry["bm25_score"] = round(float(item["bm25_score"]), 4)
                    entry["semantic_rank"] = item["semantic_rank"]
                    entry["semantic_score"] = round(float(item["semantic_score"]), 4)
                top5_export.append(entry)
            comparison_examples[qid]["results_top5"][method] = top5_export

    eval_df = pd.DataFrame(records)
    eval_df.to_csv(outputs_dir / "eval_per_query.csv", index=False)

    metric_cols = [
        "precision@5", "recall@5", "f1@5", "mrr@5", "map@5",
        "precision@10", "recall@10", "f1@10", "mrr@10", "map@10",
        "mrr_full", "map_full",
    ]
    summary_all = eval_df.groupby("method")[metric_cols].mean().reindex(METHODS)
    summary_t2 = eval_df[eval_df["query_type"] == "tugas2_original"].groupby("method")[metric_cols].mean().reindex(METHODS)
    summary_sem = eval_df[eval_df["query_type"] == "semantik_parafrase"].groupby("method")[metric_cols].mean().reindex(METHODS)

    summary_all.to_csv(outputs_dir / "eval_summary.csv")
    summary_t2.to_csv(outputs_dir / "eval_summary_t2_subset.csv")
    summary_sem.to_csv(outputs_dir / "eval_summary_semantic_subset.csv")
    (outputs_dir / "comparison_examples.json").write_text(
        json.dumps(comparison_examples, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    save_dataset_length_chart(df, outputs_dir / "chart_dataset_length.png")
    save_metric_bar_chart(summary_all, 5, outputs_dir / "chart_metrics_k5.png")
    save_metric_bar_chart(summary_all, 10, outputs_dir / "chart_metrics_k10.png")
    save_subset_chart(summary_t2, summary_sem, outputs_dir / "chart_subset_map.png")
    save_per_query_heatmap(eval_df, queries_df, outputs_dir / "chart_per_query_ap5.png")
    save_pca_chart(df, engine.doc_embeddings, engine, outputs_dir / "chart_pca_embeddings.png")

    print("=== RINGKASAN 15 QUERY ===")
    print(summary_all[["precision@5", "recall@5", "mrr@5", "map@5", "precision@10", "recall@10", "mrr@10", "map@10", "mrr_full", "map_full"]].round(4).to_string())
    print("\n=== RINGKASAN 10 QUERY ASLI TUGAS 2 ===")
    print(summary_t2[["precision@5", "recall@5", "mrr@5", "map@5", "recall@10", "map@10"]].round(4).to_string())
    print("\n=== RINGKASAN 5 QUERY SEMANTIK PARAFRASE ===")
    print(summary_sem[["precision@5", "recall@5", "mrr@5", "map@5", "recall@10", "map@10"]].round(4).to_string())
    print("\n=== DATASET STATS ===")
    print(f"Docs: {dataset_stats['clean_rows']}, Vocab: {dataset_stats['vocab_size_inverted_index']}, Emb: {dataset_stats['embedding_shape']}, Over 128 words: {dataset_stats['docs_over_128_words']}")


if __name__ == "__main__":
    main()
