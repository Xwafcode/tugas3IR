import base64
import html
import json
import subprocess
import tempfile
from pathlib import Path

import fitz
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
HTML_PATH = ROOT / "LAPORAN_TUGAS3_TKI.html"
PDF_PATH = ROOT / "LAPORAN_TUGAS3_TKI.pdf"


def img_uri(path: Path) -> str:
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def esc(text) -> str:
    return html.escape(str(text))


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


def render_pdf(html_text: str, out_pdf: Path):
    HTML_PATH.write_text(html_text, encoding="utf-8")
    browser = find_browser()
    with tempfile.TemporaryDirectory() as prof:
        cmd = [
            browser,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--no-proxy-server",
            f"--user-data-dir={prof}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            HTML_PATH.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True, timeout=60, capture_output=True)


def fmt_id(val: float, digits: int = 4) -> str:
    return f"{float(val):.{digits}f}".replace(".", ",")


def build_toc_html(entries):
    rows = []
    for label, page, indent in entries:
        cls = "toc-row toc-sub" if indent else "toc-row"
        rows.append(
            f"<div class='{cls}'>"
            f"<span class='toc-label'>{esc(label)}</span>"
            f"<span class='toc-dots'></span>"
            f"<span class='toc-page'>{esc(page)}</span>"
            f"</div>"
        )
    return "".join(rows)


def build_html(toc_entries, fig_entries, tbl_entries, ctx):
    qdf = ctx["qdf"]
    stats = ctx["stats"]
    fstats = ctx["fstats"]
    meta = stats["embedding_metadata"]
    comp = ctx["comp"]
    eval_df = ctx["eval_df"]
    sum_all = ctx["sum_all"]
    sum_t2 = ctx["sum_t2"]
    sum_sem = ctx["sum_sem"]

    method_label = {
        "tfidf": "TF-IDF + cosine",
        "bm25": "BM25",
        "semantic": "Semantic Search",
        "hybrid": "Hybrid Search",
    }

    def rows_eval_all():
        out_rows = []
        for k in [5, 10]:
            cols = [f"precision@{k}", f"recall@{k}", f"mrr@{k}", f"map@{k}"]
            bests = {c: sum_all[c].max() for c in cols}
            for m in ["tfidf", "bm25", "semantic", "hybrid"]:
                tds = [f"<td class='center'>{k}</td><td>{method_label[m]}</td>"]
                for c in cols:
                    v = float(sum_all.loc[m, c])
                    bold = abs(v - bests[c]) < 1e-9
                    tds.append(f"<td class='num'>{'<strong>' if bold else ''}{fmt_id(v)}{'</strong>' if bold else ''}</td>")
                out_rows.append("<tr>" + "".join(tds) + "</tr>")
        return "".join(out_rows)

    def rows_eval_subset(k):
        out_rows = []
        for subset_label, sdf in [("asli Tugas 2", sum_t2), ("parafrase", sum_sem)]:
            cols = [f"precision@{k}", f"recall@{k}", f"mrr@{k}", f"map@{k}"]
            bests = {c: sdf[c].max() for c in cols}
            for m in ["tfidf", "bm25", "semantic", "hybrid"]:
                tds = [f"<td>{subset_label}</td><td>{method_label[m]}</td>"]
                for c in cols:
                    v = float(sdf.loc[m, c])
                    bold = abs(v - bests[c]) < 1e-9
                    tds.append(f"<td class='num'>{'<strong>' if bold else ''}{fmt_id(v)}{'</strong>' if bold else ''}</td>")
                out_rows.append("<tr>" + "".join(tds) + "</tr>")
        return "".join(out_rows)

    def rows_queries():
        r = []
        for row in qdf.itertuples():
            grp = "Asli Tugas 2" if row.query_type == "tugas2_original" else "Parafrase"
            nrel = len([x for x in str(row.relevant_doc_ids).split(",") if x.strip()])
            r.append(
                f"<tr><td class='center'>{esc(row.query_id)}</td>"
                f"<td>{esc(row.query)}</td>"
                f"<td class='center'>{grp}</td>"
                f"<td class='center'>{nrel}</td></tr>"
            )
        return "".join(r)

    def rows_criteria():
        r = []
        for row in qdf.itertuples():
            r.append(
                f"<tr><td class='center'>{esc(row.query_id)}</td>"
                f"<td>{esc(row.relevant_doc_ids)}</td>"
                f"<td>{esc(row.criteria)}</td></tr>"
            )
        return "".join(r)

    def rows_df_idf():
        return "".join(
            f"<tr><td>{esc(x['raw'])}</td>"
            f"<td><code>{esc(x['stemmed'])}</code></td>"
            f"<td class='num'>{x['df']}</td>"
            f"<td class='num'>{fmt_id(x['idf_tfidf'])}</td>"
            f"<td class='num'>{fmt_id(x['idf_bm25'])}</td></tr>"
            for x in fstats["df_idf_rows"]
        )

    def rows_top5(qid, method):
        item = comp[qid]
        rel = set(item["relevant_doc_ids"])
        out_r = []
        for x in item["results_top5"][method]:
            out_r.append(
                f"<tr><td class='center'>{x['rank']}</td>"
                f"<td class='center'>{esc(x['doc_id'])}</td>"
                f"<td>{esc(x['title'])}</td>"
                f"<td class='num'>{fmt_id(x['score'], 5 if method=='hybrid' else 4)}</td>"
                f"<td class='center'>{1 if x['doc_id'] in rel else 0}</td></tr>"
            )
        return "".join(out_r)

    def rows_top5_hybrid(qid):
        item = comp[qid]
        rel = set(item["relevant_doc_ids"])
        out_r = []
        for x in item["results_top5"]["hybrid"]:
            out_r.append(
                f"<tr><td class='center'>{x['rank']}</td>"
                f"<td class='center'>{esc(x['doc_id'])}</td>"
                f"<td>{esc(x['title'])}</td>"
                f"<td class='center'>{x['bm25_rank']}</td>"
                f"<td class='center'>{x['semantic_rank']}</td>"
                f"<td class='num'>{fmt_id(x['score'], 4)}</td>"
                f"<td class='center'>{1 if x['doc_id'] in rel else 0}</td></tr>"
            )
        return "".join(out_r)

    def rows_case(qid):
        item = comp[qid]
        rel = set(item["relevant_doc_ids"])
        out_r = []
        for m, mname in [("bm25", "BM25"), ("semantic", "Semantic")]:
            for x in item["results_top5"][m]:
                out_r.append(
                    f"<tr><td class='center'>{mname}</td>"
                    f"<td class='center'>{x['rank']}</td>"
                    f"<td class='center'>{esc(x['doc_id'])}</td>"
                    f"<td class='num'>{fmt_id(x['score'], 4)}</td>"
                    f"<td class='center'>{1 if x['doc_id'] in rel else 0}</td>"
                    f"<td>{esc(x['title'])}</td></tr>"
                )
        return "".join(out_r)

    def rows_per_query_ap():
        p5 = eval_df.pivot(index="query_id", columns="method", values="map@5")
        out_r = []
        for row in qdf.itertuples():
            qid = row.query_id
            vals = [float(p5.loc[qid, m]) for m in ["tfidf", "bm25", "semantic", "hybrid"]]
            mx = max(vals)
            tds = [f"<td class='center'>{esc(qid)}</td><td>{esc(row.query)}</td>"]
            for v in vals:
                bold = abs(v - mx) < 1e-9 and len(set(round(a, 6) for a in vals)) > 1
                tds.append(f"<td class='num'>{'<strong>' if bold else ''}{fmt_id(v)}{'</strong>' if bold else ''}</td>")
            out_r.append("<tr>" + "".join(tds) + "</tr>")
        return "".join(out_r)

    def rows_wtl():
        w = fstats["wtl"]
        return (
            f"<tr><td>Semantic Search terhadap BM25</td><td class='center'>{w['sem_vs_bm25']['t2']}</td><td class='center'>{w['sem_vs_bm25']['para']}</td><td class='center'>{w['sem_vs_bm25']['all']}</td></tr>"
            f"<tr><td>Hybrid Search terhadap BM25</td><td class='center'>{w['hyb_vs_bm25']['t2']}</td><td class='center'>{w['hyb_vs_bm25']['para']}</td><td class='center'>{w['hyb_vs_bm25']['all']}</td></tr>"
            f"<tr><td>Hybrid Search terhadap Semantic Search</td><td class='center'>{w['hyb_vs_sem']['t2']}</td><td class='center'>{w['hyb_vs_sem']['para']}</td><td class='center'>{w['hyb_vs_sem']['all']}</td></tr>"
        )

    uri_tok = img_uri(OUT / "chart_model_tokens.png")
    uri_map = img_uri(OUT / "chart_map_academic.png")
    uri_diff = img_uri(OUT / "chart_ap5_diff.png")
    uri_home = img_uri(OUT / "sciseek_home.png")
    uri_cmp = img_uri(OUT / "sciseek_compare.png")
    uri_eval = img_uri(OUT / "sciseek_eval.png")

    html_doc = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Laporan Tugas 3 Temu Kembali Informasi - SciSeek</title>
<style>
  @page {{
    size: A4;
    margin: 24mm 25mm 24mm 28mm;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Times, Georgia, serif;
      font-size: 11pt;
      color: #111111;
    }}
  }}
  @page :first {{
    margin: 28mm 25mm 25mm 25mm;
    @bottom-center {{
      content: none;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 10.7pt;
    line-height: 1.44;
    color: #111111;
    margin: 0;
    padding: 0;
    text-align: justify;
  }}
  .cover {{
    height: 242mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    align-items: center;
    text-align: center;
    page-break-after: always;
  }}
  .cover p {{
    text-indent: 0;
    text-align: center;
  }}
  .cover-top h1 {{
    font-size: 14pt;
    font-weight: bold;
    text-transform: uppercase;
    margin: 0 0 10px 0;
    letter-spacing: 0.02em;
  }}
  .cover-top h2 {{
    font-size: 13pt;
    font-weight: bold;
    line-height: 1.45;
    margin: 0 0 22px 0;
  }}
  .cover-purpose {{
    font-size: 11.5pt;
    line-height: 1.6;
    margin: 0;
  }}
  .cover-emblem {{
    width: 118px;
    height: 118px;
    border-radius: 50%;
    border: 2px solid #222222;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    font-size: 11pt;
    font-weight: bold;
    letter-spacing: 0.08em;
    color: #222222;
  }}
  .cover-emblem span {{
    font-size: 7.5pt;
    font-weight: normal;
    letter-spacing: 0.14em;
    margin-top: 4px;
  }}
  .cover-author {{
    font-size: 11.5pt;
    line-height: 1.7;
  }}
  .cover-author p {{
    margin: 0 0 6px 0;
    text-align: center;
  }}
  .cover-author table {{
    margin: 0 auto;
    border: none;
    width: auto;
    font-size: 11.5pt;
  }}
  .cover-author td {{
    border: none;
    background: transparent !important;
    padding: 2px 16px;
    text-align: left;
  }}
  .cover-inst {{
    font-size: 12.5pt;
    font-weight: bold;
    line-height: 1.55;
    text-transform: uppercase;
  }}
  .page-break {{ page-break-before: always; }}
  h1.front-title {{
    font-size: 12.5pt;
    font-weight: bold;
    text-transform: uppercase;
    text-align: center;
    margin: 0 0 18px 0;
    letter-spacing: 0.02em;
  }}
  h1.bab {{
    font-size: 12.5pt;
    font-weight: bold;
    text-transform: uppercase;
    text-align: center;
    margin: 0 0 4px 0;
    page-break-after: avoid;
  }}
  h1.bab-sub {{
    font-size: 12.5pt;
    font-weight: bold;
    text-transform: uppercase;
    text-align: center;
    margin: 0 0 16px 0;
    page-break-after: avoid;
  }}
  h2.sub {{
    font-size: 11.5pt;
    font-weight: bold;
    margin: 14px 0 6px 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 8px 0;
    text-indent: 1cm;
  }}
  p.noindent, .caption, .source-note, .formula, .code-box, .ref-item {{
    text-indent: 0;
  }}
  ol, ul {{
    margin: 4px 0 10px 0;
    padding-left: 24px;
  }}
  li {{
    margin-bottom: 3px;
    text-align: justify;
  }}
  .toc-row {{
    display: flex;
    align-items: baseline;
    font-size: 9.8pt;
    line-height: 1.38;
  }}
  .toc-sub {{
    padding-left: 16px;
    font-size: 9.5pt;
  }}
  .toc-dots {{
    flex: 1;
    border-bottom: 1px dotted #555555;
    margin: 0 6px;
  }}
  .toc-page {{
    min-width: 18px;
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  .caption-table {{
    font-size: 9.8pt;
    text-align: center;
    margin: 10px 0 4px 0;
    text-indent: 0;
    page-break-after: avoid;
  }}
  .caption-fig {{
    font-size: 9.6pt;
    text-align: center;
    margin: 4px 0 4px 0;
    text-indent: 0;
  }}
  .source-note {{
    font-size: 8.6pt;
    color: #333333;
    margin: 0 0 10px 0;
    line-height: 1.35;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 0 0 6px 0;
    font-size: 9.2pt;
    line-height: 1.35;
  }}
  table.compact {{ font-size: 8.5pt; }}
  th {{
    background: #E6E3DF;
    color: #111111;
    font-weight: bold;
    border: 0.7pt solid #888888;
    padding: 4.5px 6px;
    text-align: left;
  }}
  td {{
    border: 0.7pt solid #AAAAAA;
    padding: 4px 6px;
    vertical-align: top;
    text-align: left;
  }}
  tbody tr:nth-child(even) td {{
    background: #FAF9F7;
  }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  td.center, th.center {{ text-align: center; }}
  .formula {{
    text-align: center;
    margin: 8px 0 10px 0;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 10.6pt;
    line-height: 1.5;
  }}
  .code-box {{
    background: #F4F4F4;
    border: 0.7pt solid #CCCCCC;
    padding: 8px 10px;
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.2pt;
    line-height: 1.38;
    white-space: pre-wrap;
    margin: 6px 0 10px 0;
    page-break-inside: avoid;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 9pt;
  }}
  .fig-wrap {{
    text-align: center;
    margin: 10px 0 10px 0;
    page-break-inside: avoid;
  }}
  .fig-wrap img {{
    max-width: 82%;
    height: auto;
    border: 0.5pt solid #DDDDDD;
  }}
  .fig-wrap.noborder img {{
    border: none;
  }}
  .ref-item {{
    padding-left: 28px;
    text-indent: -28px;
    margin-bottom: 7px;
    font-size: 10.3pt;
    line-height: 1.45;
  }}
  .flow-wrap {{
    margin: 10px 0 6px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
</style>
</head>
<body>

<section class="cover">
  <div class="cover-top">
    <h1>LAPORAN TUGAS 3</h1>
    <h2>SciSeek: Mesin Pencari Berita Sains Wikipedia<br>dengan Semantic Search dan Hybrid Search</h2>
    <p class="cover-purpose">Disusun untuk memenuhi Tugas 3<br>Mata Kuliah Temu Kembali Informasi</p>
  </div>

  <div class="cover-emblem">
    UMM
    <span>INFORMATIKA</span>
  </div>

  <div class="cover-author">
    <p>Disusun oleh</p>
    <table>
      <tr><td>Nawaf</td><td>433</td></tr>
    </table>
  </div>

  <div class="cover-inst">
    PROGRAM STUDI INFORMATIKA<br>
    FAKULTAS TEKNIK<br>
    UNIVERSITAS MUHAMMADIYAH MALANG<br>
    2026
  </div>
</section>

<section class="page-break">
  <h1 class="front-title">DAFTAR ISI</h1>
  {build_toc_html(toc_entries)}
</section>

<section class="page-break">
  <h1 class="front-title">DAFTAR GAMBAR</h1>
  {build_toc_html(fig_entries)}
</section>

<section class="page-break">
  <h1 class="front-title">DAFTAR TABEL</h1>
  {build_toc_html(tbl_entries)}
</section>

<section class="page-break">
  <h1 class="bab" data-toc="BAB 1">BAB 1</h1>
  <h1 class="bab-sub">PENDAHULUAN</h1>

  <h2 class="sub" data-toc-sub="1.1 Latar Belakang">1.1 Latar Belakang</h2>
  <p>Pengguna sering memakai kata yang berbeda untuk menyebut konsep yang sama. Penelitian Furnas dkk. pada lima bidang aplikasi menemukan bahwa peluang dua orang memilih istilah yang sama untuk satu objek kurang dari 0,20 [1]. Bagi mesin pencari, perbedaan kosakata ini menjadi kendala karena dokumen yang relevan dapat terlewat hanya karena istilah di dalam query tidak sama persis dengan teks artikel.</p>
  <p>Tugas 1 menghasilkan koleksi 144 artikel sains, teknologi, dan pendidikan tinggi dari Wikipedia Bahasa Indonesia. Tugas 2 memanfaatkan koleksi tersebut untuk membangun mesin pencari dengan dua metode klasik, yaitu TF-IDF dengan cosine similarity dan BM25. Kedua metode tersebut mencocokkan kata secara langsung, sehingga artikel yang membahas topik serupa dengan istilah berbeda berpotensi tidak masuk lima teratas.</p>
  <p>Sebagai contoh, pengguna yang mengetik “lomba karya ilmiah dan riset pelajar sekolah” sebenarnya mencari artikel kompetisi sains siswa seperti <em>Olimpiade Sains Nasional Indonesia</em> (D13). Karena kata lomba, karya ilmiah, dan riset pelajar tidak tertulis persis di artikel D13, TF-IDF tidak memasukkannya ke daftar kandidat dan BM25 menempatkannya di peringkat 49 dengan skor 0,0000. Tugas 3 menambahkan Semantic Search berbasis vektor kalimat untuk menangani kasus seperti ini.</p>
  <p>Meskipun demikian, metode klasik tetap perlu dipertahankan. Pengujian BEIR pada 18 dataset menunjukkan bahwa BM25 merupakan pembanding yang tangguh, sedangkan pencarian berbasis vektor sering tertinggal saat dipakai di luar data latihnya [2]. Oleh karena itu, proyek ini tidak mengganti BM25, melainkan menggabungkannya dengan Semantic Search melalui Hybrid Search (Reciprocal Rank Fusion) dan mengevaluasi apakah penggabungan tersebut menghasilkan performa yang lebih seimbang.</p>

  <h2 class="sub" data-toc-sub="1.2 Rumusan Masalah">1.2 Rumusan Masalah</h2>
  <ol>
    <li>Bagaimana merepresentasikan koleksi artikel Wikipedia dan query pengguna menjadi vektor numerik yang dapat dibandingkan?</li>
    <li>Bagaimana hasil Semantic Search dibandingkan dengan TF-IDF dan BM25 pada koleksi, query, dan ground truth yang sama?</li>
    <li>Apakah penggabungan peringkat BM25 dan Semantic Search melalui RRF memberikan hasil yang lebih baik dibandingkan masing-masing metode?</li>
    <li>Pada karakteristik query seperti apa setiap metode unggul atau gagal, dan faktor apa yang menyebabkannya?</li>
  </ol>

  <h2 class="sub" data-toc-sub="1.3 Tujuan">1.3 Tujuan</h2>
  <ol>
    <li>Membangun Semantic Search menggunakan model Sentence Transformers dan perhitungan cosine similarity.</li>
    <li>Membandingkan Semantic Search dengan TF-IDF dan BM25 menggunakan dataset, query, dan ground truth yang sama.</li>
    <li>Menerapkan pengayaan Opsi 1 berupa Hybrid Search (RRF) dan mengukur hasilnya.</li>
    <li>Menganalisis perbedaan hasil antarmetode melalui beberapa kasus query konkret.</li>
    <li>Menyediakan prototipe web SciSeek berbasis FastAPI dan Streamlit untuk mencoba serta membandingkan keempat metode.</li>
  </ol>

  <h2 class="sub" data-toc-sub="1.4 Ruang Lingkup">1.4 Ruang Lingkup</h2>
  <p>Koleksi dibatasi pada 144 artikel hasil crawling Tugas 1 tanpa pengambilan data ulang. Evaluasi memakai 15 query (10 query asli Tugas 2 dan 5 query parafrase semantik) dengan nilai K = 5 dan K = 10. Model embedding dipakai apa adanya tanpa pelatihan ulang. Dari dua pilihan pengayaan pada instruksi tugas [3], dipilih Opsi 1 (Hybrid Search), sehingga sistem hanya mengembalikan daftar dokumen relevan dan tidak menyusun jawaban generatif. Sistem menghitung kedekatan geometris antar representasi vektor, bukan memahami makna seperti manusia.</p>

  <h2 class="sub" data-toc-sub="1.5 Penelitian Terkait">1.5 Penelitian Terkait</h2>
  <p>Pencarian berbasis kata telah lama dipelajari melalui pembobotan term oleh Salton dan Buckley [4] serta kerangka probabilistik BM25 oleh Robertson dan Zaragoza [5]. Di sisi lain, pendekatan berbasis vektor seperti Sentence-BERT [6] mengubah teks menjadi embedding yang dapat dibandingkan memakai cosine similarity. Dense Passage Retrieval [7] membuktikan bahwa pencarian vektor dapat melampaui BM25 pada tanya jawab domain terbuka, tetapi temuan BEIR [2] dan Mr. TyDi [8] menunjukkan bahwa pada banyak skenario lintas domain dan multibahasa, BM25 tetap kuat dan penggabungan peringkat dengan RRF [9] saling melengkapi. Tabel 1.1 merangkum keterkaitan penelitian tersebut dengan proyek ini.</p>

  <div class="caption-table" data-tbl="Tabel 1.1 Penelitian yang berkaitan dengan proyek">Tabel 1.1 Penelitian yang berkaitan dengan proyek</div>
  <table>
    <thead><tr><th style="width:22%">Penelitian</th><th style="width:45%">Temuan utama</th><th style="width:33%">Kaitan dengan proyek</th></tr></thead>
    <tbody>
      <tr><td>Karpukhin dkk. [7]</td><td>Pencarian vektor mengungguli BM25 pada akurasi 20 bagian teratas untuk tanya jawab domain terbuka.</td><td>Menjadi dasar penerapan pencarian berbasis embedding.</td></tr>
      <tr><td>Thakur dkk. [2]</td><td>BM25 tangguh pada 18 dataset, sedangkan model vektor kerap tertinggal di luar data latihnya.</td><td>BM25 tetap dipertahankan sebagai pembanding utama.</td></tr>
      <tr><td>Zhang dkk. [8]</td><td>Pada 11 bahasa termasuk Indonesia, gabungan BM25 dan dense retrieval mengungguli masing-masing metode.</td><td>Mendukung pengujian Hybrid Search pada teks bahasa Indonesia.</td></tr>
      <tr><td>Cormack dkk. [9]</td><td>Reciprocal Rank Fusion (RRF) menggabungkan peringkat tanpa perlu pelatihan bobot baru.</td><td>Dipakai untuk menggabungkan peringkat BM25 dan Semantic Search.</td></tr>
      <tr><td>Bruch dkk. [10]</td><td>Pencarian leksikal dan vektor saling melengkapi, namun nilai konstanta k pada RRF memengaruhi hasil.</td><td>Menjadi catatan dalam pemilihan parameter k = 60.</td></tr>
    </tbody>
  </table>

  <h2 class="sub" data-toc-sub="1.6 Pengembangan dari Tugas 2">1.6 Pengembangan dari Tugas 2</h2>
  <p>Seluruh 144 dokumen, 10 query asli, dan metode klasik dari Tugas 2 dipertahankan agar perbandingan bersifat adil. Ringkasan penambahan pada Tugas 3 disajikan pada Tabel 1.2.</p>

  <div class="caption-table" data-tbl="Tabel 1.2 Perubahan dari Tugas 2 ke Tugas 3">Tabel 1.2 Perubahan dari Tugas 2 ke Tugas 3</div>
  <table>
    <thead><tr><th style="width:24%">Bagian</th><th style="width:36%">Tugas 2</th><th style="width:40%">Tugas 3</th></tr></thead>
    <tbody>
      <tr><td>Koleksi dokumen</td><td>144 artikel Wikipedia</td><td>144 artikel yang sama (telah memenuhi batas minimal 100)</td></tr>
      <tr><td>Metode pencarian</td><td>TF-IDF + cosine dan BM25</td><td>Ditambah Semantic Search dan Hybrid Search (RRF)</td></tr>
      <tr><td>Query evaluasi</td><td>10 query kata kunci</td><td>10 query asli Tugas 2 dan 5 query parafrase semantik</td></tr>
      <tr><td>Metrik evaluasi</td><td>Precision, Recall, dan F1</td><td>Precision@K, Recall@K, MRR, dan MAP pada K=5 dan K=10</td></tr>
      <tr><td>Prototipe web</td><td>Streamlit dua metode</td><td>SciSeek (FastAPI dan Streamlit Cloud) empat metode</td></tr>
    </tbody>
  </table>
</section>

<section class="page-break">
  <h1 class="bab" data-toc="BAB 2">BAB 2</h1>
  <h1 class="bab-sub">DATASET DAN PERSIAPAN DATA</h1>

  <h2 class="sub" data-toc-sub="2.1 Sumber dan Karakteristik Dataset">2.1 Sumber dan Karakteristik Dataset</h2>
  <p>Dataset berasal dari hasil crawling Tugas 1 pada Wikipedia Bahasa Indonesia [11] yang diambil pada 14 sampai 15 Oktober 2026. Setiap baris mewakili satu artikel dengan enam kolom utama seperti terlihat pada Tabel 2.1. Topik dokumen mencakup kementerian, universitas dan institut teknologi, ilmu komputer, antariksa, teknologi pangan, etika teknologi, serta sejarah dan kompetisi sains.</p>

  <div class="caption-table" data-tbl="Tabel 2.1 Struktur dataset">Tabel 2.1 Struktur dataset</div>
  <table>
    <thead><tr><th style="width:18%">Kolom</th><th style="width:32%">Keterangan</th><th style="width:50%">Contoh nilai</th></tr></thead>
    <tbody>
      <tr><td><code>doc_id</code></td><td>Identitas unik dokumen</td><td>D13</td></tr>
      <tr><td><code>title</code></td><td>Judul artikel</td><td>Olimpiade Sains Nasional Indonesia</td></tr>
      <tr><td><code>content</code></td><td>Isi teks artikel</td><td>Olimpiade Sains Nasional (OSN), sempat diubah namanya menjadi...</td></tr>
      <tr><td><code>url</code></td><td>Tautan sumber artikel</td><td>https://id.wikipedia.org/wiki/Olimpiade_Sains_Nasional</td></tr>
      <tr><td><code>crawl_date</code></td><td>Waktu pengambilan data</td><td>2026-10-14T23:46:00+07:00</td></tr>
      <tr><td><code>source</code></td><td>Sumber koleksi</td><td>Wikipedia Bahasa Indonesia</td></tr>
    </tbody>
  </table>

  <p>Ringkasan statistik koleksi ditampilkan pada Tabel 2.2. Panjang isi berkisar antara 40 hingga 745 kata dengan rata-rata 131,66 kata dan median 99 kata. Jumlah kata berbeda setelah prapemrosesan klasik mencapai 4.019 term dengan rata-rata panjang 104,24 token per dokumen.</p>

  <div class="caption-table" data-tbl="Tabel 2.2 Statistik koleksi dokumen">Tabel 2.2 Statistik koleksi dokumen</div>
  <table>
    <thead><tr><th style="width:62%">Ukuran</th><th class="num" style="width:38%">Nilai</th></tr></thead>
    <tbody>
      <tr><td>Jumlah dokumen unik bersih</td><td class="num">144</td></tr>
      <tr><td>Panjang isi terpendek dan terpanjang</td><td class="num">40 dan 745 kata</td></tr>
      <tr><td>Median dan rata-rata panjang isi</td><td class="num">99,0 dan 131,66 kata</td></tr>
      <tr><td>Dokumen sampai 80 kata</td><td class="num">53</td></tr>
      <tr><td>Dokumen 81 sampai 128 kata</td><td class="num">40</td></tr>
      <tr><td>Dokumen 129 sampai 250 kata</td><td class="num">37</td></tr>
      <tr><td>Dokumen lebih dari 250 kata</td><td class="num">14</td></tr>
      <tr><td>Kosakata unik setelah prapemrosesan (inverted index)</td><td class="num">4.019</td></tr>
      <tr><td>Rata-rata panjang dokumen setelah prapemrosesan (avgdl)</td><td class="num">104,24 token</td></tr>
    </tbody>
  </table>
  <p class="source-note">Panjang isi dihitung dari kolom content sebelum prapemrosesan. Rata-rata token dihitung dari gabungan title dan content setelah prapemrosesan klasik.</p>

  <h2 class="sub" data-toc-sub="2.2 Pemeriksaan dan Pembersihan Data">2.2 Pemeriksaan dan Pembersihan Data</h2>
  <p>Pemeriksaan otomatis dilakukan untuk memastikan seluruh dokumen memiliki identitas unik, tidak memuat nilai kosong (null), tidak berisi teks kosong, dan tidak memiliki duplikasi konten maupun URL. Hasil pemeriksaan menunjukkan seluruh 144 baris bersih (0 nilai kosong, 0 konten kosong, 0 duplikasi <code>doc_id</code>, dan 0 duplikasi <code>content</code>). Karena jumlah dokumen telah melampaui ketentuan minimal 100 dokumen, tidak ada baris yang dibuang maupun ditambahkan.</p>

  <h2 class="sub" data-toc-sub="2.3 Prapemrosesan Teks">2.3 Prapemrosesan Teks</h2>
  <p>Metode klasik (TF-IDF dan BM25) memakai prapemrosesan yang konsisten dengan Tugas 2, meliputi normalisasi huruf kecil dan pembuangan tanda baca/URL, tokenisasi, pembuangan kata umum (stopword Bahasa Indonesia), serta stemming sederhana berbasis sufiks seperti ditunjukkan pada Tabel 2.3. Sebaliknya, Semantic Search memakai teks asli dengan penggabungan <code>title + ". " + content</code> tanpa stemming dan tanpa penghapusan stopword karena model Transformer dilatih menggunakan kalimat utuh.</p>

  <div class="caption-table" data-tbl="Tabel 2.3 Contoh prapemrosesan untuk metode klasik">Tabel 2.3 Contoh prapemrosesan untuk metode klasik</div>
  <table>
    <thead><tr><th style="width:24%">Tahap</th><th style="width:76%">Hasil teks</th></tr></thead>
    <tbody>
      <tr><td>Teks asli</td><td>Teknologi pangan adalah aplikasi ilmu pangan dalam pengolahan hasil pertanian.</td></tr>
      <tr><td>Normalisasi</td><td>teknologi pangan adalah aplikasi ilmu pangan dalam pengolahan hasil pertanian</td></tr>
      <tr><td>Tokenisasi</td><td>teknologi | pangan | adalah | aplikasi | ilmu | pangan | dalam | pengolahan | hasil | pertanian</td></tr>
      <tr><td>Stopword dibuang</td><td>teknologi | pangan | aplikasi | ilmu | pangan | pengolahan | hasil | pertanian</td></tr>
      <tr><td>Stemming sederhana</td><td>teknologi | pang | aplikasi | ilmu | pang | pengolah | hasil | pertani</td></tr>
    </tbody>
  </table>

  <h2 class="sub" data-toc-sub="2.4 Rancangan Query">2.4 Rancangan Query</h2>
  <p>Evaluasi menggunakan 15 query seperti pada Tabel 2.4. Sepuluh query pertama (Q1 sampai Q10) dipertahankan persis dari Tugas 2 agar hasil dapat dibandingkan secara berkesinambungan. Lima query tambahan (Q11 sampai Q15) disusun dalam bentuk kalimat parafrase untuk menguji kemampuan sistem ketika kosakata query berbeda dari judul dokumen.</p>

  <div class="caption-table" data-tbl="Tabel 2.4 Daftar 15 query uji dan jumlah dokumen relevan">Tabel 2.4 Daftar 15 query uji dan jumlah dokumen relevan</div>
  <table class="compact">
    <thead><tr><th class="center" style="width:9%">ID</th><th style="width:59%">Query</th><th class="center" style="width:20%">Kelompok</th><th class="center" style="width:12%">R</th></tr></thead>
    <tbody>{rows_queries()}</tbody>
  </table>
  <p class="source-note">R adalah jumlah dokumen berlabel relevan pada ground truth untuk setiap query.</p>

  <h2 class="sub" data-toc-sub="2.5 Kriteria Relevansi dan Ground Truth">2.5 Kriteria Relevansi dan Ground Truth</h2>
  <p>Evaluasi koleksi uji memerlukan dokumen, query, dan label relevansi yang konsisten bagi semua metode [12]. Untuk Q1 sampai Q10, label relevansi mengikuti ground truth Tugas 2. Untuk Q11 sampai Q15, penilaian dilakukan secara manual dengan membaca isi teks dokumen target berdasarkan kesesuaian pokok bahasan seperti dirangkum pada Tabel 2.5.</p>

  <div class="caption-table" data-tbl="Tabel 2.5 Ground truth dan kriteria relevansi">Tabel 2.5 Ground truth dan kriteria relevansi</div>
  <table class="compact">
    <thead><tr><th class="center" style="width:8%">ID</th><th style="width:24%">doc_id relevan</th><th style="width:68%">Kriteria relevansi</th></tr></thead>
    <tbody>{rows_criteria()}</tbody>
  </table>
</section>

<section class="page-break">
  <h1 class="bab" data-toc="BAB 3">BAB 3</h1>
  <h1 class="bab-sub">METODE</h1>

  <h2 class="sub" data-toc-sub="3.1 Alur Sistem">3.1 Alur Sistem</h2>
  <p>Sistem dibagi menjadi dua tahap utama, yaitu persiapan koleksi dan pencarian. Pada tahap persiapan, teks koleksi diproses menjadi inverted index untuk metode klasik dan vektor embedding 384 dimensi untuk Semantic Search. Pada tahap pencarian, query pengguna diproses melalui kedua jalur tersebut, lalu peringkat BM25 dan Semantic Search digabungkan dengan RRF. Gambar 3.1 menunjukkan alur lengkapnya.</p>

  <div class="flow-wrap">
    <svg width="560" height="175" viewBox="0 0 560 175" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#444444"/>
        </marker>
      </defs>
      <text x="14" y="16" font-size="9.5" font-weight="bold" fill="#222222" font-family="Times New Roman">Persiapan koleksi</text>
      <rect x="14" y="28" width="110" height="44" rx="6" fill="#F2F2F2" stroke="#666666"/>
      <text x="69" y="48" font-size="8.8" text-anchor="middle" font-family="Times New Roman">144 artikel</text>
      <text x="69" y="61" font-size="8.8" text-anchor="middle" font-family="Times New Roman">Wikipedia</text>
      <line x1="124" y1="42" x2="178" y2="36" stroke="#444444" stroke-width="1.2" marker-end="url(#arrow)"/>
      <line x1="124" y1="58" x2="178" y2="66" stroke="#444444" stroke-width="1.2" marker-end="url(#arrow)"/>
      <rect x="180" y="20" width="152" height="28" rx="5" fill="#FFFFFF" stroke="#666666"/>
      <text x="256" y="37" font-size="8.4" text-anchor="middle" font-family="Times New Roman">Prapemrosesan klasik</text>
      <rect x="180" y="54" width="152" height="28" rx="5" fill="#FFFFFF" stroke="#666666"/>
      <text x="256" y="71" font-size="8.4" text-anchor="middle" font-family="Times New Roman">Encoding MiniLM-L12-v2</text>
      <line x1="332" y1="34" x2="376" y2="34" stroke="#444444" stroke-width="1.2" marker-end="url(#arrow)"/>
      <line x1="332" y1="68" x2="376" y2="68" stroke="#444444" stroke-width="1.2" marker-end="url(#arrow)"/>
      <rect x="378" y="20" width="166" height="28" rx="5" fill="#E6E3DF" stroke="#666666"/>
      <text x="461" y="37" font-size="8.4" text-anchor="middle" font-family="Times New Roman">Inverted index (4.019 term)</text>
      <rect x="378" y="54" width="166" height="28" rx="5" fill="#E6E3DF" stroke="#666666"/>
      <text x="461" y="71" font-size="8.4" text-anchor="middle" font-family="Times New Roman">Embedding (144 x 384)</text>

      <text x="14" y="106" font-size="9.5" font-weight="bold" fill="#222222" font-family="Times New Roman">Pencarian</text>
      <rect x="14" y="116" width="110" height="44" rx="6" fill="#F2F2F2" stroke="#666666"/>
      <text x="69" y="136" font-size="8.8" text-anchor="middle" font-family="Times New Roman">Query</text>
      <text x="69" y="149" font-size="8.8" text-anchor="middle" font-family="Times New Roman">pengguna</text>
      <line x1="124" y1="130" x2="178" y2="124" stroke="#444444" stroke-width="1.2" marker-end="url(#arrow)"/>
      <line x1="124" y1="146" x2="178" y2="154" stroke="#444444" stroke-width="1.2" marker-end="url(#arrow)"/>
      <rect x="180" y="110" width="152" height="28" rx="5" fill="#FFFFFF" stroke="#666666"/>
      <text x="256" y="127" font-size="8.4" text-anchor="middle" font-family="Times New Roman">Skor TF-IDF dan BM25</text>
      <rect x="180" y="144" width="152" height="28" rx="5" fill="#FFFFFF" stroke="#666666"/>
      <text x="256" y="161" font-size="8.4" text-anchor="middle" font-family="Times New Roman">Cosine similarity</text>
      <line x1="332" y1="124" x2="376" y2="136" stroke="#444444" stroke-width="1.2" marker-end="url(#arrow)"/>
      <line x1="332" y1="158" x2="376" y2="146" stroke="#444444" stroke-width="1.2" marker-end="url(#arrow)"/>
      <rect x="378" y="120" width="166" height="42" rx="5" fill="#E6E3DF" stroke="#666666"/>
      <text x="461" y="138" font-size="8.4" text-anchor="middle" font-family="Times New Roman">RRF Hybrid Search (k=60)</text>
      <text x="461" y="152" font-size="8.2" text-anchor="middle" font-family="Times New Roman">dan Top-K di SciSeek</text>
    </svg>
    <div class="caption-fig" data-fig="Gambar 3.1 Alur persiapan koleksi dan pencarian">Gambar 3.1 Alur persiapan koleksi dan pencarian</div>
    <p class="source-note">Sumber: kode proyek tugas3_ir. TF-IDF tampil sebagai pembanding dan tidak ikut digabung dalam Hybrid Search.</p>
  </div>

  <h2 class="sub" data-toc-sub="3.2 Metode Klasik TF-IDF dan BM25">3.2 Metode Klasik TF-IDF dan BM25</h2>
  <p>TF-IDF memberikan bobot lebih tinggi pada kata yang sering muncul dalam satu dokumen tetapi jarang muncul di dokumen lain [4]. Implementasi memakai <code>TfidfVectorizer</code> dari scikit-learn dengan penghalusan IDF dan <code>sublinear_tf=True</code> [13]:</p>
  <div class="formula">w(t, d) = [1 + ln f(t, d)] &times; IDF(t)<br>IDF(t) = ln [(N + 1) / (DF(t) + 1)] + 1</div>
  <p>BM25 turut mempertimbangkan saturasi frekuensi kata serta normalisasi panjang dokumen [5]. Parameter yang digunakan mengikuti standar Lucene dan Tugas 2, yaitu <code>k1 = 1,2</code> dan <code>b = 0,75</code>:</p>
  <div class="formula">IDF<sub>BM25</sub>(t) = ln [1 + (N - DF(t) + 0,5) / (DF(t) + 0,5)]<br>BM25(q, d) = &Sigma;<sub>t&isin;q</sub> IDF<sub>BM25</sub>(t) &times; [f(t, d) &times; (k1 + 1)] / [f(t, d) + k1 &times; (1 - b + b &times; dl / avgdl)]</div>
  <p>Tabel 3.1 menunjukkan pengaruh nilai DF terhadap IDF pada koleksi 144 dokumen. Kata umum seperti <em>indonesia</em> (DF = 74) memiliki bobot jauh lebih kecil dibandingkan kata spesifik seperti <em>olimpiade</em> (DF = 2).</p>

  <div class="caption-table" data-tbl="Tabel 3.1 Contoh DF dan IDF kata pada koleksi">Tabel 3.1 Contoh DF dan IDF kata pada koleksi</div>
  <table>
    <thead><tr><th>Kata asli</th><th>Term indeks</th><th class="num">DF</th><th class="num">IDF TF-IDF</th><th class="num">IDF BM25</th></tr></thead>
    <tbody>{rows_df_idf()}</tbody>
  </table>

  <p>Tabel 3.2 menampilkan contoh perhitungan BM25 untuk query Q4 (“olimpiade sains nasional”) pada tiga dokumen teratas dengan <code>avgdl = 104,24</code>. Pada D13, meskipun kata <em>sains</em> muncul 9 kali, sumbangan skor terbesar tetap berasal dari kata <em>olimpiade</em> (5,7458) yang hanya muncul 3 kali karena DF-nya jauh lebih kecil.</p>

  <div class="caption-table" data-tbl="Tabel 3.2 Perhitungan skor BM25 untuk query Q4">Tabel 3.2 Perhitungan skor BM25 untuk query Q4 (“olimpiade sains nasional”)</div>
  <table class="compact">
    <thead><tr><th class="center">ID</th><th class="num">dl</th><th class="num">f(olimpiade)</th><th class="num">Skor olimpiade</th><th class="num">f(sains)</th><th class="num">Skor sains</th><th class="num">f(nasional)</th><th class="num">Skor nasional</th><th class="num">Total BM25</th></tr></thead>
    <tbody>
      <tr><td class="center">D13</td><td class="num">158</td><td class="num">3</td><td class="num">5,7458</td><td class="num">9</td><td class="num">2,2786</td><td class="num">4</td><td class="num">2,4221</td><td class="num"><strong>10,4465</strong></td></tr>
      <tr><td class="center">D43</td><td class="num">102</td><td class="num">2</td><td class="num">5,6171</td><td class="num">0</td><td class="num">0,0000</td><td class="num">2</td><td class="num">2,1567</td><td class="num">7,7738</td></tr>
      <tr><td class="center">D53</td><td class="num">111</td><td class="num">0</td><td class="num">0,0000</td><td class="num">1</td><td class="num">1,1955</td><td class="num">5</td><td class="num">2,7402</td><td class="num">3,9357</td></tr>
    </tbody>
  </table>

  <h2 class="sub" data-toc-sub="3.3 Model Embedding dan Batas Token">3.3 Model Embedding dan Batas Token</h2>
  <p>Model embedding yang digunakan adalah <code>sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2</code> dari Hugging Face [14] dengan alasan sebagai berikut:</p>
  <ol>
    <li><strong>Dukungan bahasa Indonesia dan multibahasa:</strong> memetakan lebih dari 50 bahasa termasuk Bahasa Indonesia ke ruang vektor seragam berdimensi 384.</li>
    <li><strong>Dioptimalkan untuk parafrase:</strong> dilatih untuk kemiripan kalimat sehingga sesuai untuk menangani query deskriptif.</li>
    <li><strong>Ringan dan cepat:</strong> efisien dijalankan pada laptop lokal maupun deployment cloud.</li>
  </ol>
  <p>Batas urutan model adalah 128 token subword. Berdasarkan hasil perhitungan tokenizer pada gabungan judul dan isi artikel, panjang dokumen berkisar {fstats['tok_min']} hingga {fstats['tok_max']} token dengan median {fmt_id(fstats['tok_median'], 1)} dan rata-rata {fmt_id(fstats['tok_mean'], 2)} token. Sebanyak <strong>{fstats['tok_over_128']} dari 144 dokumen (63,9%)</strong> melampaui batas 128 token sehingga bagian akhirnya terpotong saat embedding tunggal dibuat. Sebaran panjang token ditunjukkan pada Gambar 3.2.</p>

  <div class="fig-wrap noborder">
    <img src="{uri_tok}" alt="Distribusi panjang 144 dokumen dalam token model">
    <div class="caption-fig" data-fig="Gambar 3.2 Panjang 144 dokumen dalam token model">Gambar 3.2 Panjang 144 dokumen dalam token model</div>
    <p class="source-note">Sumber: perhitungan tokenizer MiniLM-L12-v2 pada gabungan title dan content.</p>
  </div>

  <h2 class="sub" data-toc-sub="3.4 Cosine Similarity dan Pemeringkatan">3.4 Cosine Similarity dan Pemeringkatan</h2>
  <p>Seluruh embedding dokumen dan query dinormalisasi L2 (<code>normalize_embeddings=True</code>) sehingga panjang setiap vektor bernilai 1. Dengan demikian, cosine similarity dapat dihitung langsung melalui perkalian titik (dot product):</p>
  <div class="formula">cosine(q, d) = (q &middot; d) / (||q|| &times; ||d||) = q &middot; d</div>
  <p>Seluruh 144 dokumen diurutkan dari skor tertinggi ke terendah. Berbeda dari TF-IDF yang membatasi kandidat memakai inverted index, Semantic Search memberi skor pada seluruh dokumen koleksi.</p>

  <h2 class="sub" data-toc-sub="3.5 Pengayaan Hybrid Search (RRF)">3.5 Pengayaan Hybrid Search (RRF)</h2>
  <p>Skor BM25 tidak memiliki batas atas sedangkan cosine similarity berada pada rentang -1 sampai 1. Karena skala keduanya berbeda, penggabungan dilakukan berbasis peringkat menggunakan Reciprocal Rank Fusion (RRF) [9]:</p>
  <div class="formula">RRF(d) = 1 / (60 + peringkat<sub>BM25</sub>(d)) + 1 / (60 + peringkat<sub>Semantic</sub>(d))</div>
  <p>Nilai konstanta <code>k = 60</code> mengikuti rekomendasi paper asli RRF [9] dan tidak disetel ulang terhadap query uji agar evaluasi tidak bias. Sebagai contoh pada query Q14, dokumen D43 berada di peringkat 1 pada BM25 dan peringkat 1 pada Semantic Search sehingga memperoleh skor <code>1/61 + 1/61 = 0,0328</code>.</p>

  <h2 class="sub" data-toc-sub="3.6 Metrik Evaluasi">3.6 Metrik Evaluasi</h2>
  <p>Evaluasi dilakukan pada nilai K = 5 dan K = 10 secara seragam untuk keempat metode dengan empat metrik pada Tabel 3.3, di mana H adalah jumlah dokumen relevan pada Top-K dan R adalah total dokumen relevan pada ground truth.</p>

  <div class="caption-table" data-tbl="Tabel 3.3 Metrik evaluasi yang digunakan">Tabel 3.3 Metrik evaluasi yang digunakan</div>
  <table>
    <thead><tr><th style="width:22%">Metrik</th><th style="width:42%">Rumus perhitungan</th><th style="width:36%">Makna</th></tr></thead>
    <tbody>
      <tr><td>Precision@K</td><td>H / K</td><td>Proporsi hasil teratas yang relevan</td></tr>
      <tr><td>Recall@K</td><td>H / R</td><td>Proporsi dokumen relevan yang ditemukan</td></tr>
      <tr><td>MRR@K</td><td>Rata-rata 1 / peringkat relevan pertama</td><td>Kecepatan menemukan hasil relevan pertama</td></tr>
      <tr><td>MAP@K</td><td>Rata-rata [jumlah precision posisi relevan / R]</td><td>Kualitas jumlah sekaligus urutan hasil relevan</td></tr>
    </tbody>
  </table>
</section>

<section class="page-break">
  <h1 class="bab" data-toc="BAB 4">BAB 4</h1>
  <h1 class="bab-sub">IMPLEMENTASI DAN HASIL</h1>

  <h2 class="sub" data-toc-sub="4.1 Konfigurasi Eksperimen">4.1 Konfigurasi Eksperimen</h2>
  <p>Seluruh program ditulis dalam Python 3.13.0 dan diuji pada lingkungan perangkat lokal dengan GPU CUDA. Keempat metode memakai dataset, query, dan ground truth yang sama. Ringkasan konfigurasi disajikan pada Tabel 4.1.</p>

  <div class="caption-table" data-tbl="Tabel 4.1 Versi pustaka dan parameter eksperimen">Tabel 4.1 Versi pustaka dan parameter eksperimen</div>
  <table>
    <thead><tr><th style="width:32%">Komponen</th><th style="width:68%">Konfigurasi</th></tr></thead>
    <tbody>
      <tr><td>Python dan perangkat</td><td>Python 3.13.0; PyTorch {esc(meta['torch_version'])}; perangkat {esc(meta['device'])}</td></tr>
      <tr><td>Pustaka utama</td><td>sentence-transformers {esc(meta['sentence_transformers_version'])}; transformers {esc(meta['transformers_version'])}; scikit-learn 1.6.1; pandas 2.2.3; numpy 2.1.3</td></tr>
      <tr><td>Prototipe web</td><td>FastAPI + HTML/CSS/JS (SciSeek) dan Streamlit {esc('1.57.0')} (versi cloud)</td></tr>
      <tr><td>Model embedding</td><td><code>{esc(meta['model_name'])}</code>, 384 dimensi, batas 128 token</td></tr>
      <tr><td>BM25 dan Hybrid RRF</td><td>BM25: k1 = 1,2, b = 0,75; RRF: k = 60 pada seluruh 144 dokumen</td></tr>
      <tr><td>Evaluasi</td><td>15 query; K = 5 dan 10; Precision, Recall, MRR, dan MAP</td></tr>
    </tbody>
  </table>

  <h2 class="sub" data-toc-sub="4.2 Struktur Program">4.2 Struktur Program</h2>
  <p>Setiap fungsi inti dipisahkan ke dalam modul di folder <code>src/</code> agar mudah diuji dan dijalankan ulang. Potongan kode berikut adalah inti pencarian semantik dengan perkalian titik vektor ternormalisasi:</p>
  <div class="code-box">query_embedding = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)[0]
similarities = doc_embeddings @ query_embedding
order = np.argsort(-similarities)</div>
  <p>Potongan kode berikut adalah inti penggabungan peringkat Hybrid Search menggunakan RRF dengan <code>rrf_k = 60</code>:</p>
  <div class="code-box">rrf_score = 0.0
if r_bm25 is not None:
    rrf_score += 1.0 / (rrf_k + r_bm25)
if r_sem is not None:
    rrf_score += 1.0 / (rrf_k + r_sem)</div>

  <div class="caption-table" data-tbl="Tabel 4.2 Berkas program utama dan kegunaannya">Tabel 4.2 Berkas program utama dan kegunaannya</div>
  <table class="compact">
    <thead><tr><th style="width:34%">Berkas</th><th style="width:66%">Kegunaan</th></tr></thead>
    <tbody>
      <tr><td><code>src/preprocessing.py</code></td><td>Pembersihan data, prapemrosesan klasik, dan pembuatan snippet</td></tr>
      <tr><td><code>src/indexing.py</code></td><td>Pembentukan dan penyimpanan inverted index (JSON)</td></tr>
      <tr><td><code>src/tfidf_retrieval.py</code>, <code>src/bm25.py</code></td><td>Pemeringkatan metode klasik TF-IDF (VSM) dan BM25</td></tr>
      <tr><td><code>src/semantic_search.py</code></td><td>Encoding embedding dokumen/query dan cosine similarity</td></tr>
      <tr><td><code>src/hybrid_search.py</code></td><td>Penggabungan peringkat BM25 dan Semantic Search memakai RRF</td></tr>
      <tr><td><code>src/search_engine.py</code></td><td>Orkestrasi utama keempat metode pencarian</td></tr>
      <tr><td><code>src/metrics.py</code>, <code>src/run_experiments.py</code></td><td>Evaluasi Precision, Recall, MRR, MAP, serta pembuatan grafik</td></tr>
      <tr><td><code>web_app.py</code>, <code>static/</code></td><td>Prototipe web SciSeek berbasis FastAPI dengan antarmuka interaktif</td></tr>
      <tr><td><code>app.py</code>, <code>.github/workflows/keep_alive.yml</code></td><td>Versi Streamlit Cloud beserta alur kerja keep-alive otomatis</td></tr>
    </tbody>
  </table>

  <h2 class="sub" data-toc-sub="4.3 Contoh Hasil Top-5 Semantic Search">4.3 Contoh Hasil Top-5 Semantic Search</h2>
  <p>Tabel 4.3 menampilkan lima dokumen teratas Semantic Search untuk query Q14 (“lomba karya ilmiah dan riset pelajar sekolah”). Dua dokumen ground truth (D43 dan D13) berhasil menempati peringkat 1 dan 2.</p>

  <div class="caption-table" data-tbl="Tabel 4.3 Hasil Top-5 Semantic Search untuk query Q14">Tabel 4.3 Hasil Top-5 Semantic Search untuk query Q14</div>
  <table class="compact">
    <thead><tr><th class="center">No.</th><th class="center">ID</th><th>Judul dokumen</th><th class="num">Cosine</th><th class="center">Rel</th></tr></thead>
    <tbody>{rows_top5("Q14", "semantic")}</tbody>
  </table>

  <h2 class="sub" data-toc-sub="4.4 Contoh Hasil Hybrid Search">4.4 Contoh Hasil Hybrid Search</h2>
  <p>Tabel 4.4 menunjukkan hasil Hybrid Search (RRF) untuk query Q12 (“aturan moral dan tanggung jawab penggunaan komputer serta mesin”). Dokumen D120 berada di peringkat 6 pada BM25, namun naik ke peringkat 2 pada Hybrid Search karena menempati peringkat 2 pada Semantic Search.</p>

  <div class="caption-table" data-tbl="Tabel 4.4 Hasil Top-5 Hybrid Search untuk query Q12">Tabel 4.4 Hasil Top-5 Hybrid Search untuk query Q12</div>
  <table class="compact">
    <thead><tr><th class="center">No.</th><th class="center">ID</th><th>Judul dokumen</th><th class="center">BM25</th><th class="center">Semantic</th><th class="num">RRF</th><th class="center">Rel</th></tr></thead>
    <tbody>{rows_top5_hybrid("Q12")}</tbody>
  </table>

  <h2 class="sub" data-toc-sub="4.5 Hasil Evaluasi Seluruh Query">4.5 Hasil Evaluasi Seluruh Query</h2>
  <p>Tabel 4.5 merangkum rata-rata nilai keempat metode pada keseluruhan 15 query untuk K = 5 dan K = 10. Nilai tertinggi pada setiap K dicetak tebal.</p>

  <div class="caption-table" data-tbl="Tabel 4.5 Rata-rata metrik evaluasi pada 15 query">Tabel 4.5 Rata-rata metrik evaluasi pada 15 query</div>
  <table>
    <thead><tr><th class="center">K</th><th>Metode</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">MRR</th><th class="num">MAP</th></tr></thead>
    <tbody>{rows_eval_all()}</tbody>
  </table>
  <p class="source-note">Pada K = 5, TF-IDF mencatat Precision, Recall, dan MAP tertinggi, sedangkan BM25 mencatat MRR sempurna (1,0000). Pada K = 10, Hybrid Search mencapai Precision@10 (0,1667) dan Recall@10 (0,9867) tertinggi.</p>

  <h2 class="sub" data-toc-sub="4.6 Hasil Menurut Jenis Query">4.6 Hasil Menurut Jenis Query</h2>
  <p>Untuk menghindari kesimpulan yang bias, Tabel 4.6 dan Tabel 4.7 memisahkan evaluasi antara 10 query asli Tugas 2 dan 5 query parafrase semantik.</p>

  <div class="caption-table" data-tbl="Tabel 4.6 Metrik Top-5 menurut kelompok query">Tabel 4.6 Metrik Top-5 menurut kelompok query</div>
  <table>
    <thead><tr><th>Jenis</th><th>Metode</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">MRR</th><th class="num">MAP</th></tr></thead>
    <tbody>{rows_eval_subset(5)}</tbody>
  </table>

  <div class="caption-table" data-tbl="Tabel 4.7 Metrik Top-10 menurut kelompok query">Tabel 4.7 Metrik Top-10 menurut kelompok query</div>
  <table>
    <thead><tr><th>Jenis</th><th>Metode</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">MRR</th><th class="num">MAP</th></tr></thead>
    <tbody>{rows_eval_subset(10)}</tbody>
  </table>

  <div class="fig-wrap noborder">
    <img src="{uri_map}" alt="Perbandingan MAP@5 dan MAP@10 berdasarkan jenis query">
    <div class="caption-fig" data-fig="Gambar 4.1 Perbandingan MAP query asli Tugas 2 dan parafrase">Gambar 4.1 Perbandingan MAP query asli Tugas 2 dan parafrase</div>
  </div>

  <p>Pemisahan ini memperlihatkan pola yang jelas: pada 10 query asli Tugas 2 yang bertumpu pada nama entitas eksak, TF-IDF dan BM25 unggul tajam (MAP@5 = 0,9800). Sebaliknya, pada 5 query parafrase, Semantic Search berbalik unggul di seluruh metrik (MAP@5 = 0,9600 dan Recall@10 = 1,0000).</p>

  <h2 class="sub" data-toc-sub="4.7 Hasil per Query dan Selisih terhadap BM25">4.7 Hasil per Query dan Selisih terhadap BM25</h2>
  <p>Tabel 4.8 memuat nilai Average Precision (AP@5) untuk setiap query, sedangkan Gambar 4.2 menampilkan selisih AP@5 Semantic Search dan Hybrid Search terhadap BM25.</p>

  <div class="caption-table" data-tbl="Tabel 4.8 Perbandingan AP@5 per query">Tabel 4.8 Perbandingan AP@5 per query</div>
  <table class="compact">
    <thead><tr><th class="center">ID</th><th>Query</th><th class="num">TF-IDF</th><th class="num">BM25</th><th class="num">Semantic</th><th class="num">Hybrid</th></tr></thead>
    <tbody>{rows_per_query_ap()}</tbody>
  </table>

  <div class="fig-wrap noborder">
    <img src="{uri_diff}" alt="Selisih AP@5 Semantic Search dan Hybrid Search terhadap BM25">
    <div class="caption-fig" data-fig="Gambar 4.2 Selisih AP@5 Semantic Search dan Hybrid Search terhadap BM25">Gambar 4.2 Selisih AP@5 Semantic Search dan Hybrid Search terhadap BM25</div>
  </div>

  <div class="caption-table" data-tbl="Tabel 4.9 Perbandingan menang, seri, kalah AP@5">Tabel 4.9 Perbandingan menang / seri / kalah AP@5 antarmetode</div>
  <table>
    <thead><tr><th>Perbandingan</th><th class="center">Asli Tugas 2</th><th class="center">Parafrase</th><th class="center">Semua</th></tr></thead>
    <tbody>{rows_wtl()}</tbody>
  </table>
  <p class="source-note">Urutan angka: jumlah query lebih baik / sama / lebih rendah.</p>

  <h2 class="sub" data-toc-sub="4.8 Irisan Hasil BM25 dan Semantic Search">4.8 Irisan Hasil BM25 dan Semantic Search</h2>
  <p>Hybrid Search efektif apabila kedua metode penyusunnya menemukan dokumen relevan yang berbeda. Pada Tabel 4.10 terlihat rata-rata hanya 1,93 dari 5 dokumen teratas yang sama antara BM25 dan Semantic Search.</p>

  <div class="caption-table" data-tbl="Tabel 4.10 Irisan Top-5 BM25 dan Semantic Search">Tabel 4.10 Irisan Top-5 BM25 dan Semantic Search</div>
  <table>
    <thead><tr><th>Jenis query</th><th class="num">Rata-rata sama</th><th class="num">Relevan di keduanya</th><th class="num">Hanya BM25</th><th class="num">Hanya Semantic</th></tr></thead>
    <tbody>
      <tr><td>Asli Tugas 2 (10)</td><td class="num">1,90</td><td class="num">9</td><td class="num">4</td><td class="num">0</td></tr>
      <tr><td>Parafrase (5)</td><td class="num">2,00</td><td class="num">8</td><td class="num">1</td><td class="num">3</td></tr>
      <tr><td>Semua (15)</td><td class="num">1,93</td><td class="num">17</td><td class="num">5</td><td class="num">3</td></tr>
    </tbody>
  </table>

  <h2 class="sub" data-toc-sub="4.9 Tampilan Prototipe SciSeek">4.9 Tampilan Prototipe SciSeek</h2>
  <p>Prototipe web <strong>SciSeek</strong> tersedia dalam dua versi yang memakai mesin pencari yang sama: versi FastAPI dengan antarmuka interaktif modern (<code>web_app.py</code>) dan versi Streamlit Cloud (<code>app.py</code>) untuk publikasi daring. Tampilan halaman pencarian, mode perbandingan empat metode, dan halaman evaluasi ditunjukkan pada Gambar 4.3 sampai Gambar 4.5.</p>

  <div class="fig-wrap">
    <img src="{uri_home}" alt="Halaman pencarian SciSeek">
    <div class="caption-fig" data-fig="Gambar 4.3 Halaman pencarian SciSeek">Gambar 4.3 Halaman pencarian SciSeek</div>
  </div>
  <div class="fig-wrap">
    <img src="{uri_cmp}" alt="Mode perbandingan empat metode SciSeek">
    <div class="caption-fig" data-fig="Gambar 4.4 Perbandingan empat metode pada SciSeek">Gambar 4.4 Perbandingan empat metode pada SciSeek</div>
  </div>
  <div class="fig-wrap">
    <img src="{uri_eval}" alt="Halaman evaluasi pada SciSeek">
    <div class="caption-fig" data-fig="Gambar 4.5 Ringkasan metrik pada halaman Evaluasi SciSeek">Gambar 4.5 Ringkasan metrik pada halaman Evaluasi SciSeek</div>
  </div>
</section>

<section class="page-break">
  <h1 class="bab" data-toc="BAB 5">BAB 5</h1>
  <h1 class="bab-sub">PEMBAHASAN</h1>

  <h2 class="sub" data-toc-sub="5.1 Analisis Hasil Evaluasi">5.1 Analisis Hasil Evaluasi</h2>
  <p>Hasil pengujian pada 15 query membuktikan bahwa tidak ada satu metode yang selalu unggul untuk seluruh jenis pertanyaan. Metode klasik (TF-IDF dan BM25) kuat pada query yang mengandung nama entitas atau istilah judul secara eksak, sedangkan Semantic Search unggul jelas ketika pengguna menuliskan pertanyaan dalam bentuk parafrase. Sementara itu, Hybrid Search (RRF) berperan sebagai penyeimbang yang meraih Recall@10 (0,9867) dan Precision@10 (0,1667) tertinggi secara keseluruhan.</p>
  <p>Pola tersebut sejalan dengan temuan pada BEIR [2] dan Mr. TyDi [8] bahwa metode leksikal dan berbasis vektor memiliki pola kesalahan yang berbeda sehingga saling melengkapi. Empat kasus berikut memperjelas penyebab perbedaan peringkat antar metode.</p>

  <h2 class="sub" data-toc-sub="5.2 Kasus Q14 Riset Pelajar">5.2 Kasus Q14 Lomba Karya Ilmiah dan Riset Pelajar Sekolah</h2>
  <p>Pada Q14, Semantic Search menemukan kedua dokumen relevan (D43 dan D13) di peringkat 1 dan 2, sedangkan BM25 hanya menemukan D43 (peringkat 1) dan menempatkan D13 di peringkat 49 dengan skor 0,0000. Perbandingan Top-5 BM25 dan Semantic Search disajikan pada Tabel 5.1.</p>
  <div class="caption-table" data-tbl="Tabel 5.1 Top-5 BM25 dan Semantic Search pada Q14">Tabel 5.1 Top-5 BM25 dan Semantic Search pada Q14</div>
  <table class="compact">
    <thead><tr><th class="center">Metode</th><th class="center">No.</th><th class="center">ID</th><th class="num">Skor</th><th class="center">Rel</th><th>Judul dokumen</th></tr></thead>
    <tbody>{rows_case("Q14")}</tbody>
  </table>

  <h2 class="sub" data-toc-sub="5.3 Kasus Q12 Etika Komputer dan Mesin">5.3 Kasus Q12 Aturan Moral Penggunaan Komputer serta Mesin</h2>
  <p>Pada Q12, BM25 menempatkan D121 di peringkat 1 namun D120 turun ke peringkat 6 karena istilah <em>aturan moral</em> dan <em>tanggung jawab</em> tidak muncul persis di teks D120. Sebaliknya, Semantic Search mengenali kedekatan vektor konsep etika dengan aturan moral sehingga menempatkan D121 dan D120 di peringkat 1 dan 2 (Tabel 5.2).</p>
  <div class="caption-table" data-tbl="Tabel 5.2 Top-5 BM25 dan Semantic Search pada Q12">Tabel 5.2 Top-5 BM25 dan Semantic Search pada Q12</div>
  <table class="compact">
    <thead><tr><th class="center">Metode</th><th class="center">No.</th><th class="center">ID</th><th class="num">Skor</th><th class="center">Rel</th><th>Judul dokumen</th></tr></thead>
    <tbody>{rows_case("Q12")}</tbody>
  </table>

  <h2 class="sub" data-toc-sub="5.4 Kasus Q02 Kampus Teknologi Bandung">5.4 Kasus Q2 Kampus Teknologi Bandung</h2>
  <p>Sebaliknya, pada query entitas spesifik Q2 (Tabel 5.3), BM25 menempatkan dokumen target D2 tepat di peringkat 1 (skor 10,6232), sedangkan Semantic Search menempatkannya di peringkat 9 karena vektor konteks <em>kampus teknologi</em> juga sangat dekat dengan dokumen perguruan tinggi teknik lain seperti D26, D58, dan D53. Hybrid Search berhasil mengangkat D2 kembali ke peringkat 1.</p>
  <div class="caption-table" data-tbl="Tabel 5.3 Top-5 BM25 dan Semantic Search pada Q2">Tabel 5.3 Top-5 BM25 dan Semantic Search pada Q2</div>
  <table class="compact">
    <thead><tr><th class="center">Metode</th><th class="center">No.</th><th class="center">ID</th><th class="num">Skor</th><th class="center">Rel</th><th>Judul dokumen</th></tr></thead>
    <tbody>{rows_case("Q2")}</tbody>
  </table>

  <h2 class="sub" data-toc-sub="5.5 Kasus Q05 Universitas Sains dan Teknologi Wuhan">5.5 Kasus Q5 Universitas Sains dan Teknologi Wuhan</h2>
  <p>Pola serupa terjadi pada Q5 (Tabel 5.4). Nama kota <em>Wuhan</em> memiliki bobot IDF sangat tinggi pada metode klasik sehingga BM25 menempatkan D12 di peringkat 1. Pada representasi vektor padat 384 dimensi, bobot nama kota tersebut terdilusi oleh frasa umum <em>universitas sains dan teknologi</em>, sehingga Semantic Search menempatkan D12 di peringkat 8. Hybrid Search kembali menyelamatkan D12 ke peringkat 3.</p>
  <div class="caption-table" data-tbl="Tabel 5.4 Top-5 BM25 dan Semantic Search pada Q5">Tabel 5.4 Top-5 BM25 dan Semantic Search pada Q5</div>
  <table class="compact">
    <thead><tr><th class="center">Metode</th><th class="center">No.</th><th class="center">ID</th><th class="num">Skor</th><th class="center">Rel</th><th>Judul dokumen</th></tr></thead>
    <tbody>{rows_case("Q5")}</tbody>
  </table>

  <h2 class="sub" data-toc-sub="5.6 Kelebihan dan Kekurangan Metode">5.6 Kelebihan dan Kekurangan Metode</h2>
  <div class="caption-table" data-tbl="Tabel 5.5 Kelebihan dan kekurangan tiap metode">Tabel 5.5 Kelebihan dan kekurangan yang terlihat pada pengujian</div>
  <table>
    <thead><tr><th style="width:22%">Metode</th><th style="width:39%">Kelebihan</th><th style="width:39%">Kekurangan</th></tr></thead>
    <tbody>
      <tr><td>TF-IDF + cosine</td><td>Sederhana, cepat, dan mudah ditelusuri bobot katanya; MAP@5 tertinggi keseluruhan.</td><td>Gagal total bila kosakata query tidak ada di artikel (misalnya D13 pada Q14).</td></tr>
      <tr><td>BM25</td><td>Sangat kuat pada nama entitas dan judul eksak; MRR sempurna (1,0000).</td><td>Rentan terhadap perbedaan kosakata parafrase dan hanya mencocokkan bentuk stem sederhana.</td></tr>
      <tr><td>Semantic Search</td><td>Unggul penuh pada query parafrase (MAP@5 = 0,9600, Recall@10 = 1,0000).</td><td>Nama entitas spesifik mudah tertutup dokumen bertopik mirip; terpotong di 128 token.</td></tr>
      <tr><td>Hybrid Search (RRF)</td><td>Recall@10 (0,9867) dan Precision@10 (0,1667) tertinggi; memperbaiki kegagalan ekstrem kedua metode.</td><td>Membutuhkan waktu dan komputasi dua jalur; tidak melihat jarak skor asli.</td></tr>
    </tbody>
  </table>

  <h2 class="sub" data-toc-sub="5.7 Faktor yang Memengaruhi Performa">5.7 Faktor yang Memengaruhi Performa</h2>
  <ol>
    <li><strong>Bentuk query:</strong> query kata kunci eksak menguntungkan BM25 dan TF-IDF, sedangkan parafrase menguntungkan Semantic Search.</li>
    <li><strong>Pemotongan token model:</strong> sebanyak 92 dari 144 dokumen melebihi batas 128 token MiniLM-L12-v2 sehingga informasi di bagian akhir tidak terbaca oleh vektor dokumen.</li>
    <li><strong>Kualitas stemmer klasik:</strong> stemming sederhana berbasis sufiks berpotensi memotong kata secara berlebihan (contoh: <em>pangan</em> menjadi <em>pang</em>).</li>
    <li><strong>Kelengkapan ground truth:</strong> pada Q1, dokumen D112 (<em>Daftar penemuan dan penciptaan Indonesia</em>) mendapat skor tertinggi pada Semantic Search namun tidak masuk label asli Tugas 2 sehingga menurunkan skor kuantitatif Semantic Search.</li>
  </ol>

  <h2 class="sub" data-toc-sub="5.8 Keterbatasan">5.8 Keterbatasan</h2>
  <p>Koleksi berasal dari satu sumber (Wikipedia Bahasa Indonesia) berjumlah 144 dokumen dengan 15 query evaluasi tanpa uji signifikansi statistik formal. Selain itu, hanya satu model embedding yang diuji tanpa teknik chunking dan tanpa penyesuaian parameter RRF maupun BM25. Kedekatan vektor yang dihitung sistem merupakan pola statistik dari data latih model, bukan pemahaman makna seperti manusia.</p>
</section>

<section class="page-break">
  <h1 class="bab" data-toc="BAB 6">BAB 6</h1>
  <h1 class="bab-sub">KESIMPULAN DAN SARAN</h1>

  <h2 class="sub" data-toc-sub="6.1 Kesimpulan">6.1 Kesimpulan</h2>
  <ol>
    <li>Semantic Search berbasis <code>paraphrase-multilingual-MiniLM-L12-v2</code> dan cosine similarity berhasil dibangun pada 144 dokumen bersih Tugas 1 serta dibandingkan secara adil dengan TF-IDF, BM25, dan Hybrid Search (RRF) pada 15 query dan ground truth yang sama.</li>
    <li>Pada keseluruhan 15 query, TF-IDF mencapai MAP@5 tertinggi (0,9173) dan BM25 mencapai MRR sempurna (1,0000), terutama didorong oleh performa kuat keduanya pada 10 query asli Tugas 2 yang berbentuk nama entitas eksak.</li>
    <li>Pada 5 query parafrase semantik, Semantic Search unggul pada seluruh metrik (Recall@5 = 0,9600, MAP@5 = 0,9600, Recall@10 = 1,0000, dan MAP@10 = 0,9886).</li>
    <li>Hybrid Search (RRF) memperoleh Recall@10 tertinggi (0,9867) dan Precision@10 tertinggi (0,1667) secara keseluruhan serta mampu memulihkan peringkat dokumen target seperti D2 pada Q2, D12 pada Q5, dan D120 pada Q12.</li>
    <li>Prototipe web <strong>SciSeek</strong> berhasil dibuat dalam dua antarmuka (FastAPI dan Streamlit Cloud) sehingga pengguna dapat mencoba pencarian bebas, melihat skor, membaca cuplikan teks, dan membandingkan keempat metode.</li>
  </ol>

  <h2 class="sub" data-toc-sub="6.2 Saran">6.2 Saran</h2>
  <ol>
    <li>Menerapkan pemecahan artikel (<em>chunking</em>) bertumpang tindih agar 92 dokumen yang melampaui 128 token model dapat terwakili secara utuh.</li>
    <li>Memperbaiki stemming bahasa Indonesia pada jalur klasik dengan pustaka berbasis kamus seperti Sastrawi.</li>
    <li>Memperluas jumlah query, melakukan pelabelan ulang dengan penilai ganda, dan menambahkan uji signifikansi statistik.</li>
    <li>Menguji kombinasi skor terkalibrasi (weighted hybrid) atau tahap pengurutan ulang (<em>cross-encoder reranking</em>) di atas peringkat awal.</li>
  </ol>
</section>

<section class="page-break">
  <h1 class="front-title" data-toc="DAFTAR PUSTAKA">DAFTAR PUSTAKA</h1>
  <div class="ref-item">[1] G. W. Furnas, T. K. Landauer, L. M. Gomez, dan S. T. Dumais, “The vocabulary problem in human-system communication,” <em>Communications of the ACM</em>, vol. 30, no. 11, hlm. 964-971, 1987.</div>
  <div class="ref-item">[2] N. Thakur, N. Reimers, A. R&uuml;ckl&eacute;, A. Srivastava, dan I. Gurevych, “BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models,” <em>NeurIPS Datasets and Benchmarks</em>, 2021, arXiv: 2104.08663.</div>
  <div class="ref-item">[3] Tim Pengampu Temu Kembali Informasi, “Tugas 3 Modern Information Retrieval: Semantic Search dan Pengembangan Sistem Pencarian,” dokumen instruksi tugas, Universitas Muhammadiyah Malang, 2026.</div>
  <div class="ref-item">[4] G. Salton dan C. Buckley, “Term-weighting approaches in automatic text retrieval,” <em>Information Processing &amp; Management</em>, vol. 24, no. 5, hlm. 513-523, 1988.</div>
  <div class="ref-item">[5] S. Robertson dan H. Zaragoza, “The probabilistic relevance framework: BM25 and beyond,” <em>Foundations and Trends in Information Retrieval</em>, vol. 3, no. 4, hlm. 333-389, 2009.</div>
  <div class="ref-item">[6] N. Reimers dan I. Gurevych, “Sentence-BERT: Sentence embeddings using Siamese BERT-networks,” dalam <em>Proceedings of EMNLP-IJCNLP 2019</em>, hlm. 3982-3992, 2019.</div>
  <div class="ref-item">[7] V. Karpukhin dkk., “Dense passage retrieval for open-domain question answering,” dalam <em>Proceedings of EMNLP 2020</em>, hlm. 6769-6781, 2020.</div>
  <div class="ref-item">[8] X. Zhang, X. Ma, P. Shi, dan J. Lin, “Mr. TyDi: A multi-lingual benchmark for dense retrieval,” dalam <em>Proceedings of the 1st Workshop on Multilingual Representation Learning</em>, hlm. 127-137, 2021.</div>
  <div class="ref-item">[9] G. V. Cormack, C. L. A. Clarke, dan S. Buettcher, “Reciprocal rank fusion outperforms Condorcet and individual rank learning methods,” dalam <em>Proceedings of the 32nd International ACM SIGIR Conference</em>, hlm. 758-759, 2009.</div>
  <div class="ref-item">[10] S. Bruch, S. Gai, dan A. Ingber, “An analysis of fusion functions for hybrid retrieval,” <em>ACM Transactions on Information Systems</em>, vol. 42, no. 1, hlm. 1-35, 2023.</div>
  <div class="ref-item">[11] Wikipedia Bahasa Indonesia, “Koleksi artikel sains, teknologi, dan pendidikan tinggi (hasil crawling Tugas 1),” 2026.</div>
  <div class="ref-item">[12] M. Sanderson, “Test collection based evaluation of information retrieval systems,” <em>Foundations and Trends in Information Retrieval</em>, vol. 4, no. 4, hlm. 247-375, 2010.</div>
  <div class="ref-item">[13] scikit-learn developers, “Feature extraction: TfidfVectorizer,” dokumentasi daring. Tersedia: https://scikit-learn.org/stable/modules/feature_extraction.html.</div>
  <div class="ref-item">[14] Sentence Transformers dan Hugging Face, “paraphrase-multilingual-MiniLM-L12-v2.” Tersedia: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2.</div>
</section>

<section class="page-break">
  <h1 class="front-title" data-toc="LAMPIRAN">LAMPIRAN</h1>
  <h2 class="sub" data-toc-sub="Lampiran 1 Tautan Dataset dan Kode">Lampiran 1 Tautan Dataset dan Kode</h2>
  <table>
    <thead><tr><th style="width:36%">Berkas</th><th style="width:64%">Lokasi</th></tr></thead>
    <tbody>
      <tr><td>Repositori kode GitHub</td><td>https://github.com/Xwafcode/tugas3IR</td></tr>
      <tr><td>Prototipe daring Streamlit</td><td>https://tugas3ir.streamlit.app/ (atau URL hasil deploy)</td></tr>
      <tr><td>Dataset 144 dokumen</td><td><code>data/dataset_crawling_ir.csv</code></td></tr>
      <tr><td>Embedding dokumen (144 x 384)</td><td><code>data/doc_embeddings.npy</code></td></tr>
      <tr><td>Notebook lengkap</td><td><code>TUGAS3_NAWAF_433.ipynb</code></td></tr>
      <tr><td>Query dan ground truth</td><td><code>evaluation/queries_t3.csv</code></td></tr>
      <tr><td>Hasil evaluasi</td><td><code>outputs/eval_summary.csv</code> dan <code>outputs/eval_per_query.csv</code></td></tr>
      <tr><td>Automasi keep-alive Streamlit</td><td><code>.github/workflows/keep_alive.yml</code></td></tr>
    </tbody>
  </table>
</section>

</body>
</html>
"""
    return html_doc


def find_page_numbers(pdf_path: Path, toc_targets, fig_targets, tbl_targets):
    doc = fitz.open(pdf_path)
    page_texts = [p.get_text() for p in doc]

    def locate(needle: str, min_page: int = 2) -> int:
        norm_needle = " ".join(needle.split()).lower()
        for idx in range(min_page - 1, len(page_texts)):
            norm_txt = " ".join(page_texts[idx].split()).lower()
            if norm_needle in norm_txt:
                return idx + 1
        return min_page

    def locate_front(needle: str) -> int:
        for idx in range(1, min(6, len(page_texts))):
            lines = [ln.strip().upper() for ln in page_texts[idx].splitlines()]
            if needle.upper() in lines:
                return idx + 1
        return 2

    bab1_page = 5
    for idx in range(2, len(page_texts)):
        lines = [ln.strip().upper() for ln in page_texts[idx].splitlines()]
        if "BAB 1" in lines and "PENDAHULUAN" in lines:
            bab1_page = idx + 1
            break

    toc_res = []
    front_map = {"DAFTAR ISI": 2, "DAFTAR GAMBAR": 3, "DAFTAR TABEL": 4}
    for label, needle, indent in toc_targets:
        if label in front_map:
            toc_res.append((label, front_map[label], indent))
        else:
            toc_res.append((label, locate(needle, bab1_page), indent))

    fig_res = [(label, locate(needle, bab1_page), False) for label, needle in fig_targets]
    tbl_res = [(label, locate(needle, bab1_page), False) for label, needle in tbl_targets]
    return toc_res, fig_res, tbl_res, len(doc)


def main():
    ctx = {
        "qdf": pd.read_csv(ROOT / "evaluation" / "queries_t3.csv"),
        "stats": json.loads((OUT / "dataset_stats.json").read_text(encoding="utf-8")),
        "fstats": json.loads((OUT / "formal_report_stats.json").read_text(encoding="utf-8")),
        "comp": json.loads((OUT / "comparison_examples.json").read_text(encoding="utf-8")),
        "eval_df": pd.read_csv(OUT / "eval_per_query.csv"),
        "sum_all": pd.read_csv(OUT / "eval_summary.csv", index_col="method"),
        "sum_t2": pd.read_csv(OUT / "eval_summary_t2_subset.csv", index_col="method"),
        "sum_sem": pd.read_csv(OUT / "eval_summary_semantic_subset.csv", index_col="method"),
    }

    toc_targets = [
        ("DAFTAR ISI", "DAFTAR ISI", False),
        ("DAFTAR GAMBAR", "DAFTAR GAMBAR", False),
        ("DAFTAR TABEL", "DAFTAR TABEL", False),
        ("BAB 1 PENDAHULUAN", "BAB 1 PENDAHULUAN", False),
        ("1.1 Latar Belakang", "1.1 Latar Belakang", True),
        ("1.2 Rumusan Masalah", "1.2 Rumusan Masalah", True),
        ("1.3 Tujuan", "1.3 Tujuan", True),
        ("1.4 Ruang Lingkup", "1.4 Ruang Lingkup", True),
        ("1.5 Penelitian Terkait", "1.5 Penelitian Terkait", True),
        ("1.6 Pengembangan dari Tugas 2", "1.6 Pengembangan dari Tugas 2", True),
        ("BAB 2 DATASET DAN PERSIAPAN DATA", "BAB 2 DATASET DAN PERSIAPAN DATA", False),
        ("2.1 Sumber dan Karakteristik Dataset", "2.1 Sumber dan Karakteristik Dataset", True),
        ("2.2 Pemeriksaan dan Pembersihan Data", "2.2 Pemeriksaan dan Pembersihan Data", True),
        ("2.3 Prapemrosesan Teks", "2.3 Prapemrosesan Teks", True),
        ("2.4 Rancangan Query", "2.4 Rancangan Query", True),
        ("2.5 Kriteria Relevansi dan Ground Truth", "2.5 Kriteria Relevansi dan Ground Truth", True),
        ("BAB 3 METODE", "BAB 3 METODE", False),
        ("3.1 Alur Sistem", "3.1 Alur Sistem", True),
        ("3.2 Metode Klasik TF-IDF dan BM25", "3.2 Metode Klasik TF-IDF dan BM25", True),
        ("3.3 Model Embedding dan Batas Token", "3.3 Model Embedding dan Batas Token", True),
        ("3.4 Cosine Similarity dan Pemeringkatan", "3.4 Cosine Similarity dan Pemeringkatan", True),
        ("3.5 Pengayaan Hybrid Search (RRF)", "3.5 Pengayaan Hybrid Search (RRF)", True),
        ("3.6 Metrik Evaluasi", "3.6 Metrik Evaluasi", True),
        ("BAB 4 IMPLEMENTASI DAN HASIL", "BAB 4 IMPLEMENTASI DAN HASIL", False),
        ("4.1 Konfigurasi Eksperimen", "4.1 Konfigurasi Eksperimen", True),
        ("4.2 Struktur Program", "4.2 Struktur Program", True),
        ("4.3 Contoh Hasil Top-5 Semantic Search", "4.3 Contoh Hasil Top-5 Semantic Search", True),
        ("4.4 Contoh Hasil Hybrid Search", "4.4 Contoh Hasil Hybrid Search", True),
        ("4.5 Hasil Evaluasi Seluruh Query", "4.5 Hasil Evaluasi Seluruh Query", True),
        ("4.6 Hasil Menurut Jenis Query", "4.6 Hasil Menurut Jenis Query", True),
        ("4.7 Hasil per Query dan Selisih terhadap BM25", "4.7 Hasil per Query dan Selisih terhadap BM25", True),
        ("4.8 Irisan Hasil BM25 dan Semantic Search", "4.8 Irisan Hasil BM25 dan Semantic Search", True),
        ("4.9 Tampilan Prototipe SciSeek", "4.9 Tampilan Prototipe SciSeek", True),
        ("BAB 5 PEMBAHASAN", "BAB 5 PEMBAHASAN", False),
        ("5.1 Analisis Hasil Evaluasi", "5.1 Analisis Hasil Evaluasi", True),
        ("5.2 Kasus Q14 Lomba Karya Ilmiah dan Riset Pelajar Sekolah", "5.2 Kasus Q14 Lomba Karya Ilmiah", True),
        ("5.3 Kasus Q12 Aturan Moral Penggunaan Komputer serta Mesin", "5.3 Kasus Q12 Aturan Moral", True),
        ("5.4 Kasus Q2 Kampus Teknologi Bandung", "5.4 Kasus Q2 Kampus Teknologi Bandung", True),
        ("5.5 Kasus Q5 Universitas Sains dan Teknologi Wuhan", "5.5 Kasus Q5 Universitas Sains", True),
        ("5.6 Kelebihan dan Kekurangan Metode", "5.6 Kelebihan dan Kekurangan Metode", True),
        ("5.7 Faktor yang Memengaruhi Performa", "5.7 Faktor yang Memengaruhi Performa", True),
        ("5.8 Keterbatasan", "5.8 Keterbatasan", True),
        ("BAB 6 KESIMPULAN DAN SARAN", "BAB 6 KESIMPULAN DAN SARAN", False),
        ("6.1 Kesimpulan", "6.1 Kesimpulan", True),
        ("6.2 Saran", "6.2 Saran", True),
        ("DAFTAR PUSTAKA", "DAFTAR PUSTAKA", False),
        ("LAMPIRAN", "LAMPIRAN", False),
        ("Lampiran 1 Tautan Dataset dan Kode", "Lampiran 1 Tautan Dataset dan Kode", True),
    ]
    fig_targets = [
        ("Gambar 3.1 Alur persiapan koleksi dan pencarian", "Gambar 3.1 Alur persiapan koleksi dan pencarian"),
        ("Gambar 3.2 Panjang 144 dokumen dalam token model", "Gambar 3.2 Panjang 144 dokumen dalam token model"),
        ("Gambar 4.1 Perbandingan MAP query asli Tugas 2 dan parafrase", "Gambar 4.1 Perbandingan MAP query asli Tugas 2 dan parafrase"),
        ("Gambar 4.2 Selisih AP@5 Semantic Search dan Hybrid Search terhadap BM25", "Gambar 4.2 Selisih AP@5 Semantic Search dan Hybrid Search terhadap BM25"),
        ("Gambar 4.3 Halaman pencarian SciSeek", "Gambar 4.3 Halaman pencarian SciSeek"),
        ("Gambar 4.4 Perbandingan empat metode pada SciSeek", "Gambar 4.4 Perbandingan empat metode pada SciSeek"),
        ("Gambar 4.5 Ringkasan metrik pada halaman Evaluasi SciSeek", "Gambar 4.5 Ringkasan metrik pada halaman Evaluasi SciSeek"),
    ]
    tbl_targets = [
        ("Tabel 1.1 Penelitian yang berkaitan dengan proyek", "Tabel 1.1 Penelitian yang berkaitan dengan proyek"),
        ("Tabel 1.2 Perubahan dari Tugas 2 ke Tugas 3", "Tabel 1.2 Perubahan dari Tugas 2 ke Tugas 3"),
        ("Tabel 2.1 Struktur dataset", "Tabel 2.1 Struktur dataset"),
        ("Tabel 2.2 Statistik koleksi dokumen", "Tabel 2.2 Statistik koleksi dokumen"),
        ("Tabel 2.3 Contoh prapemrosesan untuk metode klasik", "Tabel 2.3 Contoh prapemrosesan untuk metode klasik"),
        ("Tabel 2.4 Daftar 15 query uji dan jumlah dokumen relevan", "Tabel 2.4 Daftar 15 query uji dan jumlah dokumen relevan"),
        ("Tabel 2.5 Ground truth dan kriteria relevansi", "Tabel 2.5 Ground truth dan kriteria relevansi"),
        ("Tabel 3.1 Contoh DF dan IDF kata pada koleksi", "Tabel 3.1 Contoh DF dan IDF kata pada koleksi"),
        ("Tabel 3.2 Perhitungan skor BM25 untuk query Q4", "Tabel 3.2 Perhitungan skor BM25 untuk query Q4"),
        ("Tabel 3.3 Metrik evaluasi yang digunakan", "Tabel 3.3 Metrik evaluasi yang digunakan"),
        ("Tabel 4.1 Versi pustaka dan parameter eksperimen", "Tabel 4.1 Versi pustaka dan parameter eksperimen"),
        ("Tabel 4.2 Berkas program utama dan kegunaannya", "Tabel 4.2 Berkas program utama dan kegunaannya"),
        ("Tabel 4.3 Hasil Top-5 Semantic Search untuk query Q14", "Tabel 4.3 Hasil Top-5 Semantic Search untuk query Q14"),
        ("Tabel 4.4 Hasil Top-5 Hybrid Search untuk query Q12", "Tabel 4.4 Hasil Top-5 Hybrid Search untuk query Q12"),
        ("Tabel 4.5 Rata-rata metrik evaluasi pada 15 query", "Tabel 4.5 Rata-rata metrik evaluasi pada 15 query"),
        ("Tabel 4.6 Metrik Top-5 menurut kelompok query", "Tabel 4.6 Metrik Top-5 menurut kelompok query"),
        ("Tabel 4.7 Metrik Top-10 menurut kelompok query", "Tabel 4.7 Metrik Top-10 menurut kelompok query"),
        ("Tabel 4.8 Perbandingan AP@5 per query", "Tabel 4.8 Perbandingan AP@5 per query"),
        ("Tabel 4.9 Perbandingan menang / seri / kalah AP@5 antarmetode", "Tabel 4.9 Perbandingan menang / seri / kalah AP@5 antarmetode"),
        ("Tabel 4.10 Irisan Top-5 BM25 dan Semantic Search", "Tabel 4.10 Irisan Top-5 BM25 dan Semantic Search"),
        ("Tabel 5.1 Top-5 BM25 dan Semantic Search pada Q14", "Tabel 5.1 Top-5 BM25 dan Semantic Search pada Q14"),
        ("Tabel 5.2 Top-5 BM25 dan Semantic Search pada Q12", "Tabel 5.2 Top-5 BM25 dan Semantic Search pada Q12"),
        ("Tabel 5.3 Top-5 BM25 dan Semantic Search pada Q2", "Tabel 5.3 Top-5 BM25 dan Semantic Search pada Q2"),
        ("Tabel 5.4 Top-5 BM25 dan Semantic Search pada Q5", "Tabel 5.4 Top-5 BM25 dan Semantic Search pada Q5"),
        ("Tabel 5.5 Kelebihan dan kekurangan tiap metode", "Tabel 5.5 Kelebihan dan kekurangan yang terlihat pada pengujian"),
    ]

    dummy_toc = [(label, 0, ind) for label, _, ind in toc_targets]
    dummy_fig = [(label, 0, False) for label, _ in fig_targets]
    dummy_tbl = [(label, 0, False) for label, _ in tbl_targets]

    pass1 = build_html(dummy_toc, dummy_fig, dummy_tbl, ctx)
    render_pdf(pass1, PDF_PATH)
    toc_p, fig_p, tbl_p, total_pages = find_page_numbers(PDF_PATH, toc_targets, fig_targets, tbl_targets)

    pass2 = build_html(toc_p, fig_p, tbl_p, ctx)
    render_pdf(pass2, PDF_PATH)
    toc_p2, fig_p2, tbl_p2, total_pages2 = find_page_numbers(PDF_PATH, toc_targets, fig_targets, tbl_targets)

    if toc_p2 != toc_p or fig_p2 != fig_p or tbl_p2 != tbl_p:
        pass3 = build_html(toc_p2, fig_p2, tbl_p2, ctx)
        render_pdf(pass3, PDF_PATH)
        _, _, _, total_pages2 = find_page_numbers(PDF_PATH, toc_targets, fig_targets, tbl_targets)

    print(f"Formal PDF generated: {PDF_PATH} ({total_pages2} pages, {PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
