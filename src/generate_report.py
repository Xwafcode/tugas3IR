import base64
import html
import json
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
HTML_PATH = ROOT / "LAPORAN_TUGAS3_TKI.html"
PDF_PATH = ROOT / "LAPORAN_TUGAS3_TKI.pdf"


def img_to_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def esc(text) -> str:
    return html.escape(str(text))


def build_summary_table(df_summary: pd.DataFrame, cols, headers) -> str:
    labels = {
        "tfidf": "TF-IDF (VSM)",
        "bm25": "BM25",
        "semantic": "Semantic Search",
        "hybrid": "Hybrid (BM25 + Semantic RRF)",
    }
    best_by_col = {col: df_summary[col].max() for col in cols}
    head_html = "<tr><th>Metode</th>" + "".join(f"<th class='num'>{esc(h)}</th>" for h in headers) + "</tr>"
    rows = []
    for method in ["tfidf", "bm25", "semantic", "hybrid"]:
        row_cells = [f"<td><strong>{esc(labels[method])}</strong></td>"]
        for col in cols:
            val = float(df_summary.loc[method, col])
            is_best = abs(val - best_by_col[col]) < 1e-9
            cls = "num best" if is_best else "num"
            row_cells.append(f"<td class='{cls}'>{val:.4f}</td>")
        rows.append("<tr>" + "".join(row_cells) + "</tr>")
    return f"<table><thead>{head_html}</thead><tbody>{''.join(rows)}</tbody></table>"


def build_queries_table(qdf: pd.DataFrame) -> str:
    rows = []
    for r in qdf.itertuples():
        jenis = "Asli Tugas 2" if r.query_type == "tugas2_original" else "Semantik Parafrase"
        rows.append(
            f"<tr>"
            f"<td class='center'><strong>{esc(r.query_id)}</strong></td>"
            f"<td>{esc(r.query)}</td>"
            f"<td><code>{esc(r.relevant_doc_ids)}</code></td>"
            f"<td class='center'>{esc(jenis)}</td>"
            f"<td>{esc(r.criteria)}</td>"
            f"</tr>"
        )
    return (
        "<table class='compact'><thead><tr>"
        "<th>ID</th><th>Query</th><th>Ground Truth</th><th>Kelompok</th><th>Kriteria Relevansi</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def build_top5_comparison_block(comp: dict, qid: str) -> str:
    item = comp[qid]
    method_labels = {
        "tfidf": "TF-IDF (VSM)",
        "bm25": "BM25",
        "semantic": "Semantic Search",
        "hybrid": "Hybrid (RRF)",
    }
    rows = []
    for m in ["tfidf", "bm25", "semantic", "hybrid"]:
        entries = []
        for x in item["results_top5"][m]:
            mark = " <span class='rel-badge'>Relevan</span>" if x["is_relevant"] else ""
            title_short = x["title"] if len(x["title"]) <= 44 else x["title"][:42] + "..."
            entries.append(
                f"<div><strong>{x['rank']}. [{esc(x['doc_id'])}]</strong> {esc(title_short)} "
                f"<span class='score-muted'>({x['score']:.4f})</span>{mark}</div>"
            )
        rows.append(f"<tr><td><strong>{method_labels[m]}</strong></td><td>{''.join(entries)}</td></tr>")
    return (
        f"<div class='case-card'>"
        f"<div class='case-header'><strong>{esc(qid)}:</strong> \"{esc(item['query'])}\" "
        f"<span class='case-meta'>Ground Truth: {esc(', '.join(item['relevant_doc_ids']))}</span></div>"
        f"<table class='compact'><thead><tr><th style='width:18%'>Metode</th><th>Lima Dokumen Teratas (Top-5)</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def build_per_query_ap_table(eval_df: pd.DataFrame, qdf: pd.DataFrame) -> str:
    p5 = eval_df.pivot(index="query_id", columns="method", values="map@5")
    p10 = eval_df.pivot(index="query_id", columns="method", values="map@10")
    rows = []
    for r in qdf.itertuples():
        qid = r.query_id
        qshort = r.query if len(r.query) <= 44 else r.query[:41] + "..."
        rows.append(
            f"<tr>"
            f"<td class='center'><strong>{esc(qid)}</strong></td>"
            f"<td>{esc(qshort)}</td>"
            f"<td class='num'>{p5.loc[qid, 'tfidf']:.3f}</td>"
            f"<td class='num'>{p5.loc[qid, 'bm25']:.3f}</td>"
            f"<td class='num'>{p5.loc[qid, 'semantic']:.3f}</td>"
            f"<td class='num'>{p5.loc[qid, 'hybrid']:.3f}</td>"
            f"<td class='num'>{p10.loc[qid, 'tfidf']:.3f}</td>"
            f"<td class='num'>{p10.loc[qid, 'bm25']:.3f}</td>"
            f"<td class='num'>{p10.loc[qid, 'semantic']:.3f}</td>"
            f"<td class='num'>{p10.loc[qid, 'hybrid']:.3f}</td>"
            f"</tr>"
        )
    return (
        "<table class='compact'><thead>"
        "<tr><th rowspan='2'>ID</th><th rowspan='2'>Query</th>"
        "<th colspan='4' class='center'>AP@5</th><th colspan='4' class='center'>AP@10</th></tr>"
        "<tr><th class='num'>TF-IDF</th><th class='num'>BM25</th><th class='num'>Sem.</th><th class='num'>Hybrid</th>"
        "<th class='num'>TF-IDF</th><th class='num'>BM25</th><th class='num'>Sem.</th><th class='num'>Hybrid</th></tr>"
        "</thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    raise FileNotFoundError("Google Chrome or Microsoft Edge not found")


def main():
    stats = json.loads((OUT / "dataset_stats.json").read_text(encoding="utf-8"))
    meta = stats["embedding_metadata"]
    comp = json.loads((OUT / "comparison_examples.json").read_text(encoding="utf-8"))
    qdf = pd.read_csv(ROOT / "evaluation" / "queries_t3.csv")
    eval_df = pd.read_csv(OUT / "eval_per_query.csv")
    sum_all = pd.read_csv(OUT / "eval_summary.csv", index_col="method")
    sum_t2 = pd.read_csv(OUT / "eval_summary_t2_subset.csv", index_col="method")
    sum_sem = pd.read_csv(OUT / "eval_summary_semantic_subset.csv", index_col="method")

    img_len = img_to_data_uri(OUT / "chart_dataset_length.png")
    img_k5 = img_to_data_uri(OUT / "chart_metrics_k5.png")
    img_k10 = img_to_data_uri(OUT / "chart_metrics_k10.png")
    img_sub = img_to_data_uri(OUT / "chart_subset_map.png")
    img_heat = img_to_data_uri(OUT / "chart_per_query_ap5.png")
    img_pca = img_to_data_uri(OUT / "chart_pca_embeddings.png")
    img_proto = img_to_data_uri(OUT / "prototype_screenshot.png")
    img_proto_cmp = img_to_data_uri(OUT / "prototype_compare_screenshot.png")

    proto_parts = []
    if img_proto:
        proto_parts.append(
            f"<figure><img src='{img_proto}' alt='Tangkapan layar prototipe Streamlit mode pencarian tunggal' class='figure-img'>"
            f"<figcaption>Gambar 4.6 Tangkapan layar prototipe aplikasi web Streamlit pada mode pencarian tunggal (Semantic Search Top-5).</figcaption></figure>"
        )
    if img_proto_cmp:
        proto_parts.append(
            f"<figure><img src='{img_proto_cmp}' alt='Tangkapan layar prototipe Streamlit mode perbandingan' class='figure-img'>"
            f"<figcaption>Gambar 4.7 Tangkapan layar prototipe aplikasi web Streamlit pada mode perbandingan metode.</figcaption></figure>"
        )
    proto_section = "".join(proto_parts) if proto_parts else (
        "<p class='note'>Tangkapan layar prototipe Streamlit dapat dilihat langsung saat menjalankan "
        "<code>streamlit run app.py</code>.</p>"
    )

    table_all_k5 = build_summary_table(
        sum_all,
        ["precision@5", "recall@5", "f1@5", "mrr@5", "map@5"],
        ["Precision@5", "Recall@5", "F1@5", "MRR@5", "MAP@5"],
    )
    table_all_k10 = build_summary_table(
        sum_all,
        ["precision@10", "recall@10", "f1@10", "mrr@10", "map@10", "mrr_full", "map_full"],
        ["Precision@10", "Recall@10", "F1@10", "MRR@10", "MAP@10", "MRR Full", "MAP Full"],
    )
    table_t2 = build_summary_table(
        sum_t2,
        ["precision@5", "recall@5", "mrr@5", "map@5", "recall@10", "map@10"],
        ["P@5", "R@5", "MRR@5", "MAP@5", "R@10", "MAP@10"],
    )
    table_sem = build_summary_table(
        sum_sem,
        ["precision@5", "recall@5", "mrr@5", "map@5", "recall@10", "map@10"],
        ["P@5", "R@5", "MRR@5", "MAP@5", "R@10", "MAP@10"],
    )

    sample_q14 = comp["Q14"]["results_top5"]["semantic"]
    q14_sem_rows = "".join(
        f"<tr><td class='center'>{x['rank']}</td><td><strong>{esc(x['doc_id'])}</strong></td>"
        f"<td>{esc(x['title'])}</td><td class='num'>{x['score']:.4f}</td>"
        f"<td class='center'>{'Ya' if x['is_relevant'] else 'Tidak'}</td>"
        f"<td>{esc(x['snippet'][:145])}...</td></tr>"
        for x in sample_q14
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Laporan Tugas 3 Temu Kembali Informasi</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 15mm 15mm 15mm;
  }}
  @page :first {{
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 9.0pt;
    line-height: 1.46;
    color: #1e293b;
    margin: 0;
    padding: 0;
  }}
  .cover {{
    width: 210mm;
    height: 297mm;
    padding: 32mm 24mm 26mm 24mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background: linear-gradient(180deg, #0f172a 0%, #1e3a5f 62%, #0f766e 100%);
    color: #f8fafc;
    page-break-after: always;
  }}
  .cover-tag {{
    display: inline-block;
    border: 1px solid rgba(255,255,255,0.45);
    padding: 5px 12px;
    font-size: 9pt;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 18px;
  }}
  .cover h1 {{
    font-size: 27pt;
    line-height: 1.2;
    margin: 0 0 14px 0;
    font-weight: 700;
  }}
  .cover h2 {{
    font-size: 13.5pt;
    line-height: 1.45;
    font-weight: 400;
    color: #cbd5e1;
    margin: 0 0 28px 0;
  }}
  .cover-line {{
    width: 72px;
    height: 4px;
    background: #38bdf8;
    margin: 18px 0 26px 0;
  }}
  .cover-summary {{
    font-size: 10.5pt;
    color: #e2e8f0;
    max-width: 145mm;
    line-height: 1.65;
  }}
  .cover code {{
    background: rgba(255,255,255,0.18);
    color: #f8fafc;
    padding: 1px 5px;
    border-radius: 3px;
  }}
  .cover-meta {{
    border-top: 1px solid rgba(255,255,255,0.3);
    padding-top: 18px;
    font-size: 10pt;
    color: #e2e8f0;
  }}
  .cover-meta table {{
    border: none;
    margin: 0;
    width: auto;
  }}
  .cover-meta table tbody tr td,
  .cover-meta table tbody tr:nth-child(even) td {{
    border: none;
    background: transparent !important;
    color: #f1f5f9 !important;
    padding: 3.5px 16px 3.5px 0;
    font-size: 10pt;
  }}
  h1.chapter {{
    font-size: 15pt;
    color: #0f172a;
    border-bottom: 2.5px solid #0f766e;
    padding-bottom: 5px;
    margin-top: 20px;
    margin-bottom: 11px;
    page-break-after: avoid;
  }}
  h2.section {{
    font-size: 11.4pt;
    color: #1e3a5f;
    margin-top: 14px;
    margin-bottom: 6px;
    page-break-after: avoid;
  }}
  h3.subsection {{
    font-size: 10.1pt;
    color: #0f766e;
    margin-top: 10px;
    margin-bottom: 4px;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 8px 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 4px 0 9px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 3px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 9px 0 12px 0;
    font-size: 8.5pt;
    page-break-inside: avoid;
  }}
  table.compact {{
    font-size: 7.7pt;
  }}
  th {{
    background: #0f172a;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 5px 6px;
    border: 1px solid #cbd5e1;
  }}
  td {{
    padding: 4.5px 6px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  tbody tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  td.num, th.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  td.center, th.center {{
    text-align: center;
  }}
  td.best {{
    font-weight: 700;
    color: #0f766e;
    background: #ecfdf5 !important;
  }}
  .callout {{
    background: #f1f5f9;
    border-left: 4px solid #2563eb;
    padding: 9px 12px;
    margin: 10px 0 12px 0;
    font-size: 9.2pt;
    page-break-inside: avoid;
  }}
  .formula {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 8px 12px;
    text-align: center;
    font-family: "Cambria Math", Georgia, serif;
    font-size: 10.5pt;
    margin: 8px 0 10px 0;
    page-break-inside: avoid;
  }}
  .figure-img {{
    width: 96%;
    height: auto;
    border: 1px solid #e2e8f0;
    border-radius: 3px;
    display: block;
    margin: 0 auto;
  }}
  figure {{
    margin: 7px 0 10px 0;
    page-break-inside: avoid;
  }}
  figcaption {{
    font-size: 8.3pt;
    color: #475569;
    text-align: center;
    margin-top: 5px;
    font-style: italic;
  }}
  .case-card {{
    margin: 8px 0 11px 0;
    page-break-inside: avoid;
  }}
  .case-header {{
    background: #e2e8f0;
    color: #0f172a;
    padding: 5px 8px;
    font-size: 8.6pt;
    border: 1px solid #cbd5e1;
    border-bottom: none;
  }}
  .case-meta {{
    float: right;
    color: #334155;
    font-size: 7.9pt;
  }}
  .rel-badge {{
    display: inline-block;
    background: #dcfce7;
    color: #166534;
    border: 1px solid #86efac;
    border-radius: 3px;
    font-size: 6.7pt;
    padding: 0 3px;
    font-weight: 600;
  }}
  .score-muted {{
    color: #64748b;
    font-size: 7.1pt;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.2pt;
    background: #f1f5f9;
    padding: 1px 3px;
    border-radius: 2px;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin: 10px 0 12px 0;
    page-break-inside: avoid;
  }}
  .kpi-box {{
    border: 1px solid #cbd5e1;
    border-top: 3px solid #0f766e;
    padding: 8px 10px;
    background: #f8fafc;
    text-align: center;
  }}
  .kpi-val {{
    font-size: 14pt;
    font-weight: 700;
    color: #0f172a;
  }}
  .kpi-lbl {{
    font-size: 7.8pt;
    color: #475569;
  }}
  .page-break {{
    page-break-before: always;
  }}
  .ref-list p {{
    padding-left: 22px;
    text-indent: -22px;
    margin-bottom: 6px;
    font-size: 8.9pt;
  }}
  .diagram-wrap {{
    margin: 10px 0 12px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  .note {{
    font-size: 8.6pt;
    color: #475569;
    font-style: italic;
  }}
</style>
</head>
<body>

<section class="cover">
  <div>
    <div class="cover-tag">Laporan Tugas 3 Temu Kembali Informasi</div>
    <h1>Semantic Search dan Hybrid Search pada Koleksi Wikipedia Sains dan Teknologi</h1>
    <h2>Pengembangan Sistem Temu Kembali Informasi Modern Berbasis Sentence Transformers dengan Pembandingan TF-IDF, BM25, dan Pengayaan Reciprocal Rank Fusion (RRF)</h2>
    <div class="cover-line"></div>
    <p class="cover-summary">
      Laporan ini menyajikan perancangan, implementasi, perbandingan, dan evaluasi sistem pencarian modern
      menggunakan model embedding <code>paraphrase-multilingual-MiniLM-L12-v2</code> terhadap 144 dokumen
      hasil crawling Tugas 1. Pengujian dilakukan secara adil terhadap metode klasik Tugas 2 (TF-IDF/VSM dan BM25)
      serta pengayaan Hybrid Search menggunakan 15 query dengan ground truth yang sama.
    </p>
  </div>
  <div class="cover-meta">
    <table>
      <tr><td>Mata Kuliah</td><td>: Temu Kembali Informasi</td></tr>
      <tr><td>Bentuk Tugas</td><td>: Proyek Individu / Lanjutan Tugas 1 dan Tugas 2</td></tr>
      <tr><td>Nama / NIM</td><td>: Nawaf (433)</td></tr>
      <tr><td>Sumber Koleksi</td><td>: Wikipedia Bahasa Indonesia (144 dokumen)</td></tr>
      <tr><td>Pengayaan</td><td>: Opsi 1, Hybrid Search (BM25 + Semantic RRF)</td></tr>
      <tr><td>Tanggal Penyusunan</td><td>: Desember 2026</td></tr>
    </table>
  </div>
</section>

<h1 class="chapter">BAB I PENDAHULUAN</h1>

<h2 class="section">1.1 Latar Belakang dan Masalah Pencarian</h2>
<p>
  Pada Tugas 2, sistem temu kembali informasi telah dibangun menggunakan pendekatan klasik, yaitu TF-IDF dengan Vector Space Model (VSM) serta BM25. Kedua metode tersebut sangat efektif apabila kata kunci yang diketikkan pengguna muncul secara persis di dalam dokumen yang dicari. Namun, dalam kebutuhan pencarian sehari-hari, pengguna sering kali menulis pertanyaan dengan susunan kata yang berbeda dari judul maupun isi artikel. Misalnya, pengguna mengetikkan frasa <em>lomba karya ilmiah dan riset pelajar sekolah</em> untuk mencari artikel berjudul <em>Olimpiade Sains Nasional Indonesia</em>. Ketika kata yang dipakai berbeda, pencocokan leksikal murni dapat melewatkan dokumen yang sebenarnya relevan.
</p>
<p>
  Sebagai kelanjutan dari Tugas 1 dan Tugas 2, Tugas 3 ini mengembangkan pendekatan Temu Kembali Informasi modern melalui Semantic Search berbasis embedding teks menggunakan Sentence Transformers. Setiap dokumen dan query diubah menjadi vektor numerik padat sehingga kedekatannya dapat dihitung memakai cosine similarity. Perlu ditekankan bahwa sistem tidak benar-benar memahami makna seperti manusia, melainkan menghitung kedekatan geometris antar representasi vektor yang dipelajari oleh model dari data pelatihan.
</p>

<h2 class="section">1.2 Tujuan</h2>
<ol>
  <li>Memeriksa dan menyiapkan ulang koleksi dokumen hasil crawling Tugas 1 agar bersih dan unik.</li>
  <li>Membangun sistem Semantic Search menggunakan model embedding berbasis Transformer serta menghitung kemiripan dengan cosine similarity.</li>
  <li>Membandingkan urutan hasil dan performa Semantic Search dengan metode klasik Tugas 2 (TF-IDF/VSM dan BM25) pada dataset, query, dan ground truth yang sama.</li>
  <li>Menerapkan pengayaan Opsi 1 berupa Hybrid Search yang menggabungkan peringkat BM25 dan Semantic Search melalui Reciprocal Rank Fusion (RRF).</li>
  <li>Mengevaluasi seluruh metode menggunakan metrik Precision@K, Recall@K, MRR, dan MAP pada K=5 dan K=10.</li>
  <li>Mengembangkan prototipe aplikasi web sederhana berbasis Streamlit untuk demonstrasi pencarian dan perbandingan hasil.</li>
</ol>

<h2 class="section">1.3 Ruang Lingkup</h2>
<p>
  Koleksi yang digunakan tetap berfokus pada 144 artikel Wikipedia Bahasa Indonesia bertema sains, teknologi, pendidikan tinggi, riset, dan topik ilmiah terkait hasil crawling Tugas 1. Pembandingan mencakup empat metode, yaitu TF-IDF (VSM), BM25, Semantic Search, dan Hybrid Search (BM25 + Semantic RRF). Pengujian tidak menggunakan model generatif (RAG) karena pengayaan yang dipilih adalah Opsi 1 (Hybrid Search).
</p>

<h1 class="chapter">BAB II DATASET DAN PERSIAPAN DATA</h1>

<h2 class="section">2.1 Sumber dan Struktur Dataset</h2>
<p>
  Dataset diambil langsung dari file <code>dataset_crawling_ir.csv</code> hasil crawling Tugas 1 pada rentang waktu 14 Oktober 2026 sampai 15 Oktober 2026 dari sumber Wikipedia Bahasa Indonesia. Dataset memiliki enam kolom utama, yaitu <code>doc_id</code> (identitas unik dokumen mulai dari D1 sampai D144), <code>title</code> (judul artikel), <code>url</code> (tautan sumber Wikipedia), <code>content</code> (isi teks artikel), <code>crawl_date</code> (waktu pengambilan data), dan <code>source</code> (sumber data).
</p>

<div class="kpi-grid">
  <div class="kpi-box"><div class="kpi-val">{stats['clean_rows']}</div><div class="kpi-lbl">Dokumen Unik Bersih</div></div>
  <div class="kpi-box"><div class="kpi-val">{stats['vocab_size_inverted_index']}</div><div class="kpi-lbl">Kosakata Inverted Index</div></div>
  <div class="kpi-box"><div class="kpi-val">{stats['word_len_mean']:.1f}</div><div class="kpi-lbl">Rata-rata Kata / Dokumen</div></div>
  <div class="kpi-box"><div class="kpi-val">{stats['docs_over_128_words']}</div><div class="kpi-lbl">Dokumen &gt; 128 Kata</div></div>
</div>

<h2 class="section">2.2 Pemeriksaan Kebersihan Data</h2>
<p>
  Sebelum proses ekstraksi fitur dan embedding dijalankan, dilakukan pemeriksaan kualitas data untuk memastikan tidak ada dokumen kosong atau duplikat. Ringkasan pemeriksaan ditunjukkan pada Tabel 2.1. Karena jumlah dokumen unik mencapai 144 dokumen, koleksi ini telah memenuhi syarat minimal 100 dokumen sehingga tidak diperlukan penambahan data baru.
</p>

<table>
  <thead>
    <tr><th>Pemeriksaan</th><th class="num">Jumlah</th><th>Keterangan</th></tr>
  </thead>
  <tbody>
    <tr><td>Total baris dataset mentah</td><td class="num">{stats['raw_rows']}</td><td>Sesuai hasil crawling Tugas 1</td></tr>
    <tr><td>Nilai kosong (null) di semua kolom</td><td class="num">0</td><td>Seluruh kolom terisi lengkap</td></tr>
    <tr><td>Dokumen dengan isi kosong</td><td class="num">{stats['empty_content']}</td><td>Tidak ada baris yang perlu dihapus</td></tr>
    <tr><td>Duplikasi <code>doc_id</code></td><td class="num">{stats['duplicate_doc_id']}</td><td>Setiap dokumen memiliki ID unik (D1 sampai D144)</td></tr>
    <tr><td>Duplikasi <code>content</code></td><td class="num">{stats['duplicate_content']}</td><td>Tidak ada teks artikel kembar</td></tr>
    <tr><td>Jumlah dokumen akhir digunakan</td><td class="num">{stats['clean_rows']}</td><td>Seluruh 144 dokumen siap diproses</td></tr>
  </tbody>
</table>

<p>
  Untuk metode klasik (TF-IDF dan BM25), dilakukan prapemrosesan berupa case folding, normalisasi tanda baca, tokenisasi, penghapusan stopword Bahasa Indonesia, serta stemming sederhana berbasis sufiks seperti pada Tugas 2. Untuk Semantic Search, teks asli tidak di-stem dan tidak dihapus stopword-nya karena model Transformer justru memanfaatkan struktur kalimat alami. Judul dan isi artikel digabungkan dengan format <code>title + ". " + content</code> agar informasi judul selalu berada di awal urutan token dan tidak terpotong oleh batas panjang model.
</p>

<figure>
  <img src="{img_len}" alt="Distribusi panjang karakter dan kata dokumen" class="figure-img">
  <figcaption>Gambar 2.1 Distribusi panjang karakter dan jumlah kata pada 144 dokumen koleksi Tugas 1. Panjang minimum adalah {stats['word_len_min']} kata, median {stats['word_len_median']:.0f} kata, rata-rata {stats['word_len_mean']:.1f} kata, dan maksimum {stats['word_len_max']} kata.</figcaption>
</figure>

<h2 class="section">2.3 Daftar Query dan Ground Truth</h2>
<p>
  Evaluasi menggunakan 15 query dengan ground truth yang sama untuk seluruh metode. Sepuluh query pertama (Q1 sampai Q10) dipertahankan sama persis dengan query dan ground truth Tugas 2 agar hasil dapat dibandingkan secara langsung dengan eksperimen sebelumnya. Lima query tambahan (Q11 sampai Q15) disusun secara manual dalam bentuk parafrase atau kalimat deskriptif untuk mengamati perilaku metode klasik dan modern ketika kata kunci tidak sama persis dengan judul artikel. Penilaian relevansi dilakukan secara manual dengan membaca isi teks dokumen target untuk memastikan kecocokan topik secara langsung.
</p>

{build_queries_table(qdf)}

<h1 class="chapter page-break">BAB III METODE</h1>

<h2 class="section">3.1 Metode Klasik Pembanding (Tugas 2)</h2>
<p>
  Agar perbandingan berjalan adil, kedua metode klasik dari Tugas 2 dijalankan kembali pada dataset 144 dokumen yang sama:
</p>
<ul>
  <li><strong>TF-IDF dan Vector Space Model (VSM):</strong> menggunakan <code>TfidfVectorizer</code> dari scikit-learn dengan <code>use_idf=True</code>, <code>smooth_idf=True</code>, dan <code>sublinear_tf=True</code> pada teks hasil prapemrosesan serta penyaringan kandidat melalui inverted index (4.019 term unik). Kemiripan dihitung memakai cosine similarity.</li>
  <li><strong>BM25:</strong> menggunakan parameter standar <code>k1 = 1.2</code> dan <code>b = 0.75</code> dengan fungsi IDF berbasis <code>log(((N - df + 0.5) / (df + 0.5)) + 1)</code> yang sama dengan implementasi Tugas 2.</li>
</ul>

<h2 class="section">3.2 Semantic Search Berbasis Sentence Transformers</h2>
<p>
  Model embedding yang dipilih adalah <strong><code>{esc(meta['model_name'])}</code></strong> dari pustaka Sentence Transformers (sumber: Hugging Face Hub / SBERT). Alasan pemilihan model ini adalah sebagai berikut:
</p>
<ol>
  <li><strong>Dukungan multibahasa termasuk Bahasa Indonesia:</strong> model dilatih untuk memetakan kalimat dari lebih dari 50 bahasa, termasuk Bahasa Indonesia, ke ruang vektor yang seragam.</li>
  <li><strong>Efisien dan ringan:</strong> menghasilkan vektor padat berdimensi {meta['embedding_dim']} sehingga proses encoding 144 dokumen dan perhitungan kemiripan berjalan sangat cepat pada perangkat lokal.</li>
  <li><strong>Dioptimalkan untuk kemiripan kalimat dan parafrase:</strong> sesuai namanya, model dilatih khusus untuk tugas paraphrase mining dan semantic textual similarity sehingga cocok untuk query deskriptif.</li>
</ol>
<p>
  Setiap dokumen dan query direpresentasikan sebagai vektor ternormalisasi L2 (<code>normalize_embeddings=True</code>). Karena seluruh vektor sudah memiliki panjang satuan (||u|| = ||v|| = 1), perhitungan cosine similarity dapat disederhanakan menjadi perkalian titik (dot product):
</p>
<div class="formula">cosine_similarity(q, d) = (q &middot; d) / (||q|| &times; ||d||) = q &middot; d</div>
<p>
  Nilai skor berada pada rentang -1 sampai 1, di mana skor yang semakin mendekati 1 menandakan posisi vektor query dan dokumen semakin berdekatan di ruang representasi model.
</p>

<h2 class="section">3.3 Pengayaan Opsi 1: Hybrid Search dengan Reciprocal Rank Fusion (RRF)</h2>
<p>
  Pengayaan yang dipilih adalah <strong>Opsi 1 (Hybrid Search)</strong> yang menggabungkan peringkat dari BM25 dan Semantic Search menggunakan metode Reciprocal Rank Fusion (RRF). RRF dipilih karena skor mentah BM25 (tidak terbatas di atas) dan skor cosine similarity (berada di rentang -1 sampai 1) memiliki skala yang berbeda sehingga penggabungan berbasis peringkat lebih stabil dan tidak memerlukan penyesuaian bobot skala manual. Rumus RRF yang digunakan adalah:
</p>
<div class="formula">RRF(d) = 1 / (k + rank<sub>BM25</sub>(d)) + 1 / (k + rank<sub>Semantic</sub>(d)), &nbsp; dengan k = 60</div>
<p>
  Nilai <code>k = 60</code> merupakan konstanta standar yang direkomendasikan oleh Cormack et al. (2009) untuk meredam dominasi peringkat paling atas secara berlebihan dan memberikan apresiasi lebih baik pada dokumen yang konsisten muncul di kedua metode.
</p>

<h2 class="section">3.4 Alur Sistem</h2>
<div class="diagram-wrap">
  <svg width="650" height="195" viewBox="0 0 650 195" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 0 L 10 5 L 0 10 z" fill="#475569"/>
      </marker>
    </defs>
    <rect x="8" y="68" width="108" height="58" rx="6" fill="#0f172a"/>
    <text x="62" y="93" fill="#ffffff" font-size="10.5" font-weight="bold" text-anchor="middle">Dataset Tugas 1</text>
    <text x="62" y="109" fill="#cbd5e1" font-size="8.5" text-anchor="middle">144 Dok. Wikipedia</text>

    <line x1="116" y1="84" x2="152" y2="42" stroke="#475569" stroke-width="1.5" marker-end="url(#arr)"/>
    <line x1="116" y1="110" x2="152" y2="150" stroke="#475569" stroke-width="1.5" marker-end="url(#arr)"/>

    <rect x="155" y="14" width="142" height="56" rx="6" fill="#0f766e"/>
    <text x="226" y="38" fill="#ffffff" font-size="10" font-weight="bold" text-anchor="middle">Jalur Klasik</text>
    <text x="226" y="53" fill="#ccfbf1" font-size="8.3" text-anchor="middle">Preprocessing + Inv. Index</text>

    <rect x="155" y="122" width="142" height="56" rx="6" fill="#2563eb"/>
    <text x="226" y="146" fill="#ffffff" font-size="10" font-weight="bold" text-anchor="middle">Jalur Semantik</text>
    <text x="226" y="161" fill="#dbeafe" font-size="8.3" text-anchor="middle">MiniLM-L12-v2 (384 dim.)</text>

    <line x1="297" y1="42" x2="334" y2="42" stroke="#475569" stroke-width="1.5" marker-end="url(#arr)"/>
    <line x1="297" y1="150" x2="334" y2="150" stroke="#475569" stroke-width="1.5" marker-end="url(#arr)"/>

    <rect x="337" y="14" width="118" height="56" rx="6" fill="#f1f5f9" stroke="#0f766e" stroke-width="1.5"/>
    <text x="396" y="38" fill="#0f172a" font-size="9.5" font-weight="bold" text-anchor="middle">TF-IDF &amp; BM25</text>
    <text x="396" y="53" fill="#475569" font-size="8.1" text-anchor="middle">Peringkat Leksikal</text>

    <rect x="337" y="122" width="118" height="56" rx="6" fill="#f1f5f9" stroke="#2563eb" stroke-width="1.5"/>
    <text x="396" y="146" fill="#0f172a" font-size="9.5" font-weight="bold" text-anchor="middle">Cosine Similarity</text>
    <text x="396" y="161" fill="#475569" font-size="8.1" text-anchor="middle">Peringkat Vektor</text>

    <line x1="455" y1="54" x2="495" y2="85" stroke="#475569" stroke-width="1.5" marker-end="url(#arr)"/>
    <line x1="455" y1="138" x2="495" y2="108" stroke="#475569" stroke-width="1.5" marker-end="url(#arr)"/>

    <rect x="498" y="68" width="144" height="58" rx="6" fill="#b45309"/>
    <text x="570" y="92" fill="#ffffff" font-size="10" font-weight="bold" text-anchor="middle">Hybrid RRF (k=60)</text>
    <text x="570" y="108" fill="#fef3c7" font-size="8.2" text-anchor="middle">Top-K, Evaluasi, &amp; UI</text>
  </svg>
  <figcaption style="text-align:center;">Gambar 3.1 Diagram alur sistem temu kembali informasi yang mengintegrasikan jalur klasik, semantik, dan penggabungan RRF.</figcaption>
</div>

<h2 class="section">3.5 Metrik Evaluasi</h2>
<p>
  Seluruh metode dievaluasi pada nilai K yang konsisten, yaitu <strong>K = 5</strong> dan <strong>K = 10</strong>, serta dilengkapi nilai MRR dan MAP pada seluruh peringkat (144 dokumen):
</p>
<ul>
  <li><strong>Precision@K:</strong> proporsi dokumen relevan di antara K dokumen teratas (jumlah relevan di Top-K dibagi K).</li>
  <li><strong>Recall@K:</strong> proporsi dokumen relevan yang berhasil ditemukan di antara seluruh dokumen relevan pada ground truth.</li>
  <li><strong>MRR@K (Mean Reciprocal Rank):</strong> rata-rata kebalikan peringkat dokumen relevan pertama (1 / rank<sub>pertama</sub>) untuk semua query; bernilai 0 jika tidak ditemukan dalam Top-K.</li>
  <li><strong>MAP@K (Mean Average Precision):</strong> rata-rata nilai Average Precision per query, yaitu rata-rata precision pada setiap posisi dokumen relevan yang muncul dalam Top-K dibagi total jumlah dokumen relevan pada query tersebut.</li>
</ul>

<h1 class="chapter page-break">BAB IV IMPLEMENTASI DAN HASIL</h1>

<h2 class="section">4.1 Konfigurasi Eksperimen</h2>
<p>
  Eksperimen dijalankan menggunakan Python 3.13.0 pada perangkat Windows dengan akselerasi GPU CUDA. Rincian pustaka, model, dan parameter utama ditampilkan pada Tabel 4.1.
</p>

<table>
  <thead>
    <tr><th style="width:36%">Komponen / Parameter</th><th>Nilai Konfigurasi</th></tr>
  </thead>
  <tbody>
    <tr><td>Model embedding</td><td><code>{esc(meta['model_name'])}</code></td></tr>
    <tr><td>Dimensi embedding dan ukuran matriks</td><td>{meta['embedding_dim']} dimensi (matriks 144 &times; 384, float32)</td></tr>
    <tr><td>Batas panjang token (<code>max_seq_length</code>)</td><td>{meta['max_seq_length']} token subword</td></tr>
    <tr><td>Normalisasi vektor dan batch size</td><td>L2 (<code>normalize_embeddings=True</code>), batch size = {meta['batch_size']}</td></tr>
    <tr><td>Perangkat inferensi</td><td><code>{esc(meta['device'])}</code> (PyTorch {esc(meta['torch_version'])})</td></tr>
    <tr><td>Versi pustaka utama</td><td><code>sentence-transformers {esc(meta['sentence_transformers_version'])}</code>, <code>transformers {esc(meta['transformers_version'])}</code>, <code>scikit-learn 1.6.1</code>, <code>pandas 2.2.3</code>, <code>numpy 2.1.3</code>, <code>streamlit 1.57.0</code></td></tr>
    <tr><td>Parameter BM25 dan RRF</td><td>BM25: <code>k1 = 1.2</code>, <code>b = 0.75</code>; Hybrid RRF: <code>k = 60</code></td></tr>
  </tbody>
</table>

<h2 class="section">4.2 Contoh Hasil Top-5 Semantic Search</h2>
<p>
  Tabel 4.2 menampilkan contoh keluaran Top-5 dari Semantic Search pada query <code>Q14</code> (<em>lomba karya ilmiah dan riset pelajar sekolah</em>), beserta skor cosine similarity, status relevansi terhadap ground truth, dan cuplikan teks untuk membantu pengguna memahami alasan dokumen ditampilkan.
</p>

<table class="compact">
  <thead>
    <tr><th class="center">Peringkat</th><th>ID</th><th>Judul Dokumen</th><th class="num">Cosine</th><th class="center">Relevan</th><th>Cuplikan Isi (Snippet)</th></tr>
  </thead>
  <tbody>{q14_sem_rows}</tbody>
</table>

<h2 class="section">4.3 Contoh Perbandingan Top-5 Antar Metode</h2>
<p>
  Berikut adalah perbandingan hasil Top-5 pada empat query yang paling jelas menunjukkan perbedaan perilaku antara pendekatan klasik (TF-IDF dan BM25), Semantic Search, dan Hybrid Search (RRF).
</p>

{build_top5_comparison_block(comp, "Q14")}
{build_top5_comparison_block(comp, "Q12")}
{build_top5_comparison_block(comp, "Q2")}
{build_top5_comparison_block(comp, "Q5")}

<h2 class="section page-break">4.4 Tabel dan Grafik Evaluasi</h2>
<p>
  Tabel 4.3 dan Tabel 4.4 menyajikan rata-rata nilai evaluasi seluruh metode pada 15 query dengan nilai K=5 dan K=10. Nilai tertinggi pada setiap kolom ditandai dengan warna hijau tebal.
</p>

<h3 class="subsection">Tabel 4.3 Rata-rata Metrik Evaluasi pada K=5 (15 Query)</h3>
{table_all_k5}

<h3 class="subsection">Tabel 4.4 Rata-rata Metrik Evaluasi pada K=10 dan Seluruh Peringkat (15 Query)</h3>
{table_all_k10}

<figure>
  <img src="{img_k5}" alt="Grafik perbandingan metrik K=5" class="figure-img">
  <figcaption>Gambar 4.1 Perbandingan Precision@5, Recall@5, MRR@5, dan MAP@5 untuk seluruh 15 query.</figcaption>
</figure>

<figure>
  <img src="{img_k10}" alt="Grafik perbandingan metrik K=10" class="figure-img">
  <figcaption>Gambar 4.2 Perbandingan Precision@10, Recall@10, MRR@10, dan MAP@10 untuk seluruh 15 query. Hybrid RRF mencapai Recall@10 tertinggi (0.9867) dan Precision@10 tertinggi (0.1667).</figcaption>
</figure>

<p>
  Untuk menghindari kesimpulan yang bias akibat perbedaan karakter query, hasil evaluasi juga dipisahkan menjadi kelompok 10 query asli Tugas 2 dan 5 query semantik parafrase seperti terlihat pada Tabel 4.5 dan Tabel 4.6.
</p>

<h3 class="subsection">Tabel 4.5 Evaluasi pada 10 Query Asli Tugas 2 (Q1 sampai Q10)</h3>
{table_t2}

<h3 class="subsection">Tabel 4.6 Evaluasi pada 5 Query Semantik Parafrase (Q11 sampai Q15)</h3>
{table_sem}

<figure>
  <img src="{img_sub}" alt="Perbandingan kelompok query" class="figure-img">
  <figcaption>Gambar 4.3 Perbandingan MAP@5 dan Recall@5 antara 10 query asli Tugas 2 (dominan kata kunci judul) dan 5 query semantik parafrase.</figcaption>
</figure>

<figure>
  <img src="{img_heat}" alt="Heatmap AP@5 per query" class="figure-img">
  <figcaption>Gambar 4.4 Peta panas nilai Average Precision (AP@5) untuk setiap query dan metode. Garis putus-putus merah memisahkan query asli Tugas 2 (Q1 sampai Q10) dari query parafrase (Q11 sampai Q15).</figcaption>
</figure>

<h2 class="section page-break">4.5 Visualisasi Ruang Vektor Embedding (PCA 2D)</h2>
<p>
  Untuk memberikan gambaran posisi relatif dokumen dan query pada ruang vektor 384 dimensi, dilakukan reduksi dimensi menjadi 2D menggunakan Principal Component Analysis (PCA). Pada Gambar 4.5 terlihat bahwa dokumen yang membahas topik serupa seperti <code>D13</code> (OSN) dan <code>D43</code> (OPSI), atau <code>D120</code> (Etika komputer) dan <code>D121</code> (Etika mesin), berada relatif berdekatan dengan query yang berkaitan. Perlu dicatat bahwa dua komponen utama PCA hanya menangkap 16.4% variansi total (9.8% dan 6.6%), sehingga gambar ini bersifat ilustratif dan tidak menggantikan perhitungan cosine similarity pada ruang penuh 384 dimensi.
</p>
<figure>
  <img src="{img_pca}" alt="Proyeksi PCA 2D embedding" class="figure-img">
  <figcaption>Gambar 4.5 Proyeksi PCA 2D dari 144 vektor dokumen dan 4 contoh vektor query.</figcaption>
</figure>

<h2 class="section">4.6 Prototipe Aplikasi Web (Streamlit)</h2>
<p>
  Prototipe dibangun menggunakan Streamlit pada file <code>app.py</code>. Aplikasi menerima input query dari pengguna (termasuk lima tombol contoh query cepat), mengubah query menjadi embedding menggunakan model yang sama, lalu menampilkan minimal lima dokumen teratas lengkap dengan identitas <code>doc_id</code>, judul, skor kemiripan, cuplikan teks relevan, dan tautan sumber Wikipedia. Pengguna juga dapat berpindah ke mode <em>Perbandingan Metode</em> untuk melihat peringkat Semantic Search, Hybrid RRF, BM25, dan TF-IDF secara berdampingan.
</p>
{proto_section}

<h1 class="chapter page-break">BAB V PEMBAHASAN</h1>

<h2 class="section">5.1 Analisis Perbedaan Hasil Antar Metode</h2>
<p>
  Berdasarkan eksperimen terhadap 15 query, tidak ada satu metode pun yang selalu unggul di seluruh jenis pertanyaan. Setiap pendekatan memiliki keunggulan pada tipe query tertentu:
</p>
<ol>
  <li><strong>Keunggulan Semantic Search pada Query Parafrase (Contoh: Q14 dan Q12):</strong> Pada <code>Q14</code> (<em>lomba karya ilmiah dan riset pelajar sekolah</em>), TF-IDF sama sekali tidak memasukkan dokumen <code>D13</code> (<em>Olimpiade Sains Nasional Indonesia</em>) ke daftar kandidat (hanya 39 dokumen yang mengandung kata query), dan BM25 menempatkannya di peringkat 49 dengan skor 0.0000 karena istilah <em>lomba</em>, <em>karya ilmiah</em>, dan <em>riset pelajar</em> tidak muncul persis di teks artikel. Sebaliknya, Semantic Search menempatkan <code>D43</code> (OPSI) di peringkat 1 (0.567) dan <code>D13</code> di peringkat 2 (0.516), sehingga memperoleh AP@5 = 1.000. Pola serupa muncul pada <code>Q12</code> (<em>aturan moral dan tanggung jawab penggunaan komputer serta mesin</em>): BM25 menempatkan <code>D120</code> di peringkat 6 (skor 7.6075), sedangkan Semantic Search dan Hybrid RRF keduanya menempatkan <code>D121</code> dan <code>D120</code> di dua posisi teratas.</li>
  <li><strong>Keunggulan Metode Klasik pada Entitas Spesifik (Contoh: Q2 dan Q5):</strong> Pada <code>Q2</code> (<em>kampus teknologi bandung</em>) dan <code>Q5</code> (<em>universitas sains dan teknologi wuhan</em>), TF-IDF dan BM25 menempatkan dokumen target (<code>D2</code> dan <code>D12</code>) tepat di peringkat 1. Sementara itu, Semantic Search menempatkan <code>D2</code> baru di peringkat 9 dan <code>D12</code> di peringkat 8 karena vektor konteks <em>universitas/institut sains dan teknologi</em> sangat dekat dengan dokumen kampus lain seperti <code>D26</code>, <code>D58</code>, <code>D15</code>, dan <code>D8</code>. Pada embedding padat 384 dimensi, bobot nama kota spesifik seperti <em>Wuhan</em> atau <em>Bandung</em> cenderung melemah dibandingkan bobot IDF tinggi pada BM25 dan TF-IDF.</li>
  <li><strong>Pengaruh Query Luas pada Q11:</strong> Pada <code>Q11</code> (<em>pesawat luar angkasa dan penelitian antariksa</em>), metode TF-IDF dan BM25 sempat menaikkan <code>D9</code> (<em>Sains dan teknologi di Ukraina</em>) ke peringkat 3 karena kecocokan kata <em>penelitian</em> dan <em>sains</em>, sedangkan Semantic Search berhasil mengisi empat peringkat teratas seluruhnya dengan dokumen antariksa relevan (<code>D33</code>, <code>D27</code>, <code>D42</code>, <code>D32</code>).</li>
  <li><strong>Peran Penyeimbang dari Hybrid Search (RRF):</strong> Penggabungan peringkat BM25 dan Semantic Search melalui RRF terbukti mampu memperbaiki kegagalan ekstrem masing-masing metode. Pada <code>Q2</code>, RRF mengangkat kembali <code>D2</code> dari peringkat 9 (Semantic) ke peringkat 1. Pada <code>Q5</code>, RRF mengangkat <code>D12</code> dari peringkat 8 (Semantic) ke peringkat 3. Pada <code>Q12</code>, RRF menaikkan <code>D120</code> dari peringkat 6 (BM25) ke peringkat 2 sehingga AP@5 naik dari 0.500 menjadi 1.000. Pada <code>Q14</code>, RRF mengangkat <code>D13</code> dari peringkat 49 (BM25) ke peringkat 9. Pada <code>Q1</code>, RRF bahkan mengurutkan <code>D8</code> di peringkat 12, lebih baik dari TF-IDF (23), BM25 (19), dan Semantic Search (17). Secara keseluruhan pada 15 query, Hybrid RRF mencatat <strong>Recall@10 tertinggi (0.9867)</strong> dan <strong>Precision@10 tertinggi (0.1667)</strong>.</li>
</ol>

<div class="callout">
  <strong>Interpretasi Umum:</strong> Pada 10 query asli Tugas 2 yang didominasi nama entitas dan judul eksak, TF-IDF dan BM25 unggul tajam (MAP@5 = 0.9800 dibanding Semantic Search 0.6233). Namun pada 5 query parafrase, Semantic Search berbalik unggul di semua metrik (MAP@5 = 0.9600 dan MAP@10 = 0.9886 dibanding BM25 0.7420 dan 0.8039). Oleh karena itu, klaim bahwa satu metode selalu lebih baik tidak tepat; pemilihan metode harus mempertimbangkan jenis query pengguna.
</div>

<h2 class="section">5.2 Kelebihan dan Keterbatasan Sistem</h2>
<ul>
  <li><strong>Kelebihan:</strong> sistem Semantic Search mampu menangkap kedekatan vektor pada istilah berbeda (misalnya <em>aturan moral</em> dengan <em>etika</em>, serta <em>lomba pelajar</em> dengan <em>olimpiade siswa</em>). Hybrid RRF memadukan ketepatan kata kunci BM25 dengan cakupan parafrase Semantic Search tanpa perlu melatih ulang model.</li>
  <li><strong>Keterbatasan panjang konteks (<code>max_seq_length = 128</code>):</strong> model hanya membaca 128 token subword pertama. Dari 144 dokumen, terdapat <strong>{stats['docs_over_128_words']} dokumen (35.4%)</strong> yang memiliki panjang lebih dari 128 kata (maksimum {stats['word_len_max']} kata). Akibatnya, informasi yang berada di bagian akhir artikel panjang terpotong saat embedding dibuat.</li>
  <li><strong>Keterbatasan ground truth manual:</strong> pada <code>Q1</code> (<em>sains dan teknologi indonesia</em>), Semantic Search menempatkan <code>D112</code> (<em>Daftar penemuan dan penciptaan Indonesia</em>) di peringkat 1 dengan cosine 0.749. Secara topik dokumen tersebut sangat relevan, tetapi tidak termasuk daftar ground truth asli Tugas 2 (<code>D1, D3, D6, D7, D8</code>), sehingga menurunkan skor evaluasi kuantitatif Semantic Search secara tidak langsung.</li>
  <li><strong>Ukuran koleksi dan jumlah query:</strong> koleksi berisi 144 dokumen dan evaluasi menggunakan 15 query sehingga hasil belum dapat digeneralisasi ke korpus berskala jutaan dokumen maupun bahasa di luar domain sains dan teknologi.</li>
</ul>

<h2 class="section">5.3 Faktor yang Memengaruhi Performa</h2>
<p>
  Faktor utama yang memengaruhi performa sistem meliputi: (1) karakteristik query apakah berupa nama entitas eksak atau parafrase deskriptif, (2) batas pemotongan token model Transformer, (3) kualitas dan kelengkapan ground truth, (4) nilai konstanta <code>k</code> pada RRF serta parameter <code>k1</code> dan <code>b</code> pada BM25, dan (5) kualitas data awal termasuk keberadaan kalimat pengantar atau catatan pada artikel Wikipedia.
</p>

<h1 class="chapter">BAB VI KESIMPULAN DAN SARAN</h1>

<h2 class="section">6.1 Kesimpulan</h2>
<ol>
  <li>Koleksi 144 dokumen Wikipedia Bahasa Indonesia hasil crawling Tugas 1 berhasil disiapkan dalam kondisi bersih (tanpa nilai kosong maupun duplikat) dan telah memenuhi batas minimal 100 dokumen.</li>
  <li>Sistem Semantic Search berbasis <code>paraphrase-multilingual-MiniLM-L12-v2</code> (dimensi 384, normalisasi L2, cosine similarity) berhasil diimplementasikan dan dievaluasi bersama metode klasik Tugas 2 (TF-IDF/VSM dan BM25) serta pengayaan Hybrid Search (RRF, <code>k=60</code>) pada 15 query dan ground truth yang sama.</li>
  <li>Pada keseluruhan 15 query, TF-IDF mencapai MAP@5 tertinggi (0.9173) dan BM25 mencapai MRR terbaik (1.0000), terutama didorong oleh dominasi keduanya pada 10 query asli Tugas 2 yang bersifat kata kunci eksak.</li>
  <li>Pada 5 query semantik parafrase, Semantic Search unggul pada seluruh metrik (Recall@5 = 0.9600, MAP@5 = 0.9600, Recall@10 = 1.0000, MAP@10 = 0.9886), membuktikan kemampuan kedekatan vektor dalam mengatasi perbedaan kosakata antara query dan dokumen.</li>
  <li>Hybrid Search (BM25 + Semantic RRF) memberikan keseimbangan yang baik dengan meraih <strong>Recall@10 tertinggi (0.9867)</strong> dan <strong>Precision@10 tertinggi (0.1667)</strong> secara keseluruhan, serta menyelamatkan dokumen target pada query entitas spesifik seperti <code>Q2</code> dan <code>Q5</code>.</li>
  <li>Prototipe web Streamlit berhasil dibangun sehingga pengguna dapat mencoba query bebas, memeriksa cuplikan teks serta skor kemiripan, dan membandingkan keempat metode secara langsung.</li>
</ol>

<h2 class="section">6.2 Saran</h2>
<ol>
  <li>Menerapkan teknik pemotongan dokumen (<em>chunking</em>) dengan tumpang tindih agar bagian akhir dari 51 dokumen yang melebihi 128 kata tetap tercakup dalam representasi embedding.</li>
  <li>Melakukan peninjauan ulang ground truth secara lebih menyeluruh (misalnya dengan lebih dari satu penilai dan aturan relevansi bertingkat 0 sampai 2) agar dokumen yang relevan seperti <code>D112</code> pada <code>Q1</code> tercatat dengan adil.</li>
  <li>Menguji model embedding multibahasa atau khusus Bahasa Indonesia dengan batas konteks lebih panjang serta menambahkan tahap <em>cross-encoder reranking</em> setelah retrieval awal.</li>
  <li>Menguji pembobotan RRF atau kombinasi skor terkalibrasi (weighted hybrid) untuk melihat apakah keseimbangan antara query eksak dan query parafrase dapat ditingkatkan lebih lanjut.</li>
</ol>

<h1 class="chapter page-break">DAFTAR PUSTAKA DAN LAMPIRAN</h1>

<h2 class="section">Daftar Pustaka</h2>
<div class="ref-list">
  <p>Cormack, G. V., Clarke, C. L., &amp; Buettcher, S. (2009). Reciprocal rank fusion outperforms condorcet and individual rank learning methods. <em>Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval</em>, 758-759.</p>
  <p>Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. <em>Advances in Neural Information Processing Systems (NeurIPS)</em>. https://arxiv.org/abs/2005.11401</p>
  <p>Reimers, N., &amp; Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. <em>Proceedings of EMNLP-IJCNLP 2019</em>. https://arxiv.org/abs/1908.10084</p>
  <p>Robertson, S., &amp; Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. <em>Foundations and Trends in Information Retrieval</em>, 3(4), 333-389.</p>
  <p>Sentence Transformers. (2025). Semantic Search. https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html</p>
  <p>Sentence Transformers. (2025). Retrieve &amp; Rerank. https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html</p>
  <p>Sentence Transformers. (2025). Usage Documentation. https://www.sbert.net/docs/sentence_transformer/usage/usage.html</p>
  <p>Hugging Face. Model Card: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2. https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2</p>
  <p>Wikipedia Bahasa Indonesia. Koleksi artikel sains, teknologi, dan pendidikan tinggi (hasil crawling Tugas 1, 14 sampai 15 Oktober 2026).</p>
</div>

<h2 class="section">Lampiran A: Nilai Average Precision per Query</h2>
{build_per_query_ap_table(eval_df, qdf)}

<h2 class="section">Lampiran B: Struktur Berkas Proyek Tugas 3</h2>
<table>
  <thead><tr><th style="width:36%">Berkas / Direktori</th><th>Deskripsi</th></tr></thead>
  <tbody>
    <tr><td><code>data/dataset_crawling_ir.csv</code></td><td>Dataset 144 dokumen Wikipedia Bahasa Indonesia hasil crawling Tugas 1</td></tr>
    <tr><td><code>data/doc_embeddings.npy</code></td><td>Matriks embedding dokumen ternormalisasi berukuran 144 &times; 384</td></tr>
    <tr><td><code>data/embedding_metadata.json</code></td><td>Metadata model, parameter penting, dan versi pustaka</td></tr>
    <tr><td><code>evaluation/queries_t3.csv</code></td><td>Daftar 15 query uji, ground truth, kelompok, dan kriteria relevansi</td></tr>
    <tr><td><code>src/semantic_search.py</code></td><td>Implementasi Semantic Search dan cosine similarity</td></tr>
    <tr><td><code>src/hybrid_search.py</code></td><td>Implementasi pengayaan Hybrid Search BM25 + Semantic (RRF)</td></tr>
    <tr><td><code>src/tfidf_retrieval.py</code>, <code>src/bm25.py</code></td><td>Implementasi ulang metode klasik Tugas 2</td></tr>
    <tr><td><code>src/metrics.py</code>, <code>src/run_experiments.py</code></td><td>Perhitungan metrik evaluasi dan pembuatan grafik eksperimen</td></tr>
    <tr><td><code>TUGAS3_NAWAF_433.ipynb</code></td><td>Notebook lengkap yang dapat dijalankan ulang beserta output</td></tr>
    <tr><td><code>app.py</code></td><td>Prototipe aplikasi web pencarian interaktif berbasis Streamlit</td></tr>
    <tr><td><code>PANDUAN_VIDEO_DEMO.md</code></td><td>Panduan alur perekaman video demonstrasi berdurasi 5 sampai 7 menit</td></tr>
  </tbody>
</table>

</body>
</html>
"""
    HTML_PATH.write_text(html_doc, encoding="utf-8")

    browser = find_browser()
    file_url = HTML_PATH.resolve().as_uri()
    with tempfile.TemporaryDirectory() as pdf_profile:
        cmd = [
            browser,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--no-proxy-server",
            f"--user-data-dir={pdf_profile}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_PATH}",
            file_url,
        ]
        subprocess.run(cmd, check=True, timeout=45)
    print(f"HTML saved: {HTML_PATH}")
    print(f"PDF saved: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
