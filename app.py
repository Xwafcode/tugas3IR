import base64
import html
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.search_engine import SearchEngine

st.set_page_config(
    page_title="SciSeek | Cari Berita Sains",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SCENE_PATH = ROOT / "static" / "assets" / "sciseek_scene.png"
OUTPUTS_DIR = ROOT / "outputs"
EVAL_DIR = ROOT / "evaluation"

CUSTOM_CSS = """
<style>
  .stApp {
    background-color: #FFFFFF;
    color: #2B2B2B;
  }
  .block-container {
    max-width: 1120px;
    padding-top: 2rem;
    padding-bottom: 3rem;
  }
  .ss-brand {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-weight: 800;
    font-size: 1.4rem;
    color: #2E6B00;
    margin-bottom: 1rem;
  }
  .ss-brand-box {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: #58CC02;
    border-bottom: 3px solid #46A302;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #FFFFFF;
  }
  .ss-hero-title {
    font-size: 2.7rem;
    font-weight: 800;
    line-height: 1.08;
    letter-spacing: -0.03em;
    color: #2B2B2B;
    margin: 0.4rem 0 1rem 0;
  }
  .ss-card {
    background: #FFFFFF;
    border: 2px solid #E5E5E5;
    border-bottom: 5px solid #CFCFCF;
    border-radius: 18px;
    padding: 18px 20px;
    margin-bottom: 14px;
    animation: ssRise 0.45s cubic-bezier(0.34, 1.56, 0.64, 1) both;
  }
  .ss-card-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 14px;
  }
  .ss-rank {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 32px;
    height: 32px;
    border-radius: 10px;
    background: #F7F7F7;
    border: 2px solid #E5E5E5;
    font-weight: 800;
    margin-right: 10px;
    color: #2B2B2B;
  }
  .ss-rank-top {
    background: #ECFFD8;
    border-color: #B8EF87;
    color: #2E6B00;
  }
  .ss-title {
    font-weight: 800;
    font-size: 1.08rem;
    color: #2B2B2B;
  }
  .ss-id {
    font-family: Consolas, monospace;
    font-size: 0.78rem;
    color: #666666;
    font-weight: 700;
  }
  .ss-score {
    text-align: right;
    font-weight: 800;
    font-size: 1.25rem;
    color: #2E6B00;
    line-height: 1.1;
  }
  .ss-score-label {
    font-size: 0.75rem;
    color: #666666;
    font-weight: 700;
  }
  .ss-track {
    width: 100%;
    height: 10px;
    background: #EFEFEF;
    border-radius: 999px;
    margin: 10px 0;
    overflow: hidden;
  }
  .ss-fill {
    height: 100%;
    border-radius: 999px;
    background: #58CC02;
    transform-origin: left center;
    animation: ssFill 0.65s cubic-bezier(0.16, 1, 0.3, 1) both;
  }
  .ss-snippet {
    color: #4B4B4B;
    font-size: 0.94rem;
    line-height: 1.55;
    margin: 6px 0 10px 0;
  }
  .ss-link {
    color: #2E6B00 !important;
    font-weight: 700;
    text-decoration: none;
    font-size: 0.88rem;
  }
  .ss-scene-wrap {
    display: flex;
    justify-content: center;
    align-items: center;
    animation: ssFloat 3.8s ease-in-out infinite;
  }
  .ss-scene-wrap img {
    max-width: 390px;
    width: 100%;
    height: auto;
  }
  .ss-agree {
    display: inline-block;
    background: #ECFFD8;
    border: 1px solid #B8EF87;
    color: #2E6B00;
    font-size: 0.75rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 6px;
    margin-top: 4px;
  }
  div.stButton > button {
    border-radius: 14px;
    border: 2px solid #E5E5E5;
    border-bottom: 4px solid #CFCFCF;
    font-weight: 700;
    color: #2B2B2B;
    background: #FFFFFF;
  }
  div.stButton > button[kind="primary"] {
    background: #46A302;
    border: 2px solid #46A302;
    border-bottom: 4px solid #357D01;
    color: #FFFFFF;
  }
  @keyframes ssFloat {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-8px); }
  }
  @keyframes ssRise {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
  }
  @keyframes ssFill {
    from { transform: scaleX(0); }
    to { transform: scaleX(1); }
  }
  @media (prefers-reduced-motion: reduce) {
    .ss-scene-wrap, .ss-card, .ss-fill {
      animation: none !important;
    }
  }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Menyiapkan model embedding dan indeks dokumen...")
def load_engine():
    return SearchEngine(ROOT)


def scene_img_html():
    if not SCENE_PATH.exists():
        return ""
    b64 = base64.b64encode(SCENE_PATH.read_bytes()).decode("ascii")
    return f'<div class="ss-scene-wrap"><img src="data:image/png;base64,{b64}" alt="Ilustrasi SciSeek"/></div>'


def render_card(rank, item, method_key, max_score):
    if method_key == "hybrid":
        score_text = f"{item['score']:.5f}"
        score_label = "Skor RRF"
        pct = max(4, min(100, int((item["score"] / max(max_score, 1e-9)) * 100)))
        extra = (
            f"Peringkat BM25: {item['bm25_rank']} ({item['bm25_score']:.3f}) | "
            f"Peringkat Semantik: {item['semantic_rank']} ({item['semantic_score']:.3f})"
        )
    elif method_key == "bm25":
        score_text = f"{item['score']:.4f}"
        score_label = "Skor BM25"
        pct = max(4, min(100, int((item["score"] / max(max_score, 1e-9)) * 100)))
        extra = "Metode: BM25"
    else:
        score_text = f"{item['score']:.4f}"
        score_label = "Cosine Similarity"
        pct = max(4, min(100, int(item["score"] * 100)))
        extra = "Metode: Semantic Search" if method_key == "semantic" else "Metode: TF-IDF (VSM)"

    rank_cls = "ss-rank ss-rank-top" if rank == 1 else "ss-rank"
    title_html = html.escape(str(item["title"]))
    doc_id_html = html.escape(str(item["doc_id"]))
    snippet_html = html.escape(str(item["snippet"]))
    url_html = html.escape(str(item["url"]))

    st.markdown(
        f"""
        <div class="ss-card">
          <div class="ss-card-top">
            <div style="display:flex;align-items:flex-start;">
              <span class="{rank_cls}">{rank}</span>
              <div>
                <div class="ss-title">{title_html}</div>
                <div class="ss-id">{doc_id_html}</div>
              </div>
            </div>
            <div>
              <div class="ss-score">{score_text}</div>
              <div class="ss-score-label">{score_label}</div>
            </div>
          </div>
          <div class="ss-track"><div class="ss-fill" style="width:{pct}%;"></div></div>
          <p class="ss-snippet">{snippet_html}</p>
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
            <span class="ss-id">{html.escape(extra)}</span>
            <a class="ss-link" href="{url_html}" target="_blank" rel="noopener noreferrer">Buka sumber Wikipedia</a>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <div class="ss-brand">
      <span class="ss-brand-box">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="11" cy="11" r="7"></circle>
          <line x1="20" y1="20" x2="16.2" y2="16.2"></line>
        </svg>
      </span>
      <span>sciseek</span>
    </div>
    """,
    unsafe_allow_html=True,
)

engine = load_engine()

if "ss_query" not in st.session_state:
    st.session_state["ss_query"] = "lomba karya ilmiah dan riset pelajar sekolah"

col_left, col_right = st.columns([1.3, 0.9], gap="large")
with col_left:
    st.markdown('<h1 class="ss-hero-title">Cari berita sains</h1>', unsafe_allow_html=True)
    query_val = st.text_input(
        "Pertanyaan atau kata kunci",
        value=st.session_state["ss_query"],
        placeholder="Contoh: lomba karya ilmiah dan riset pelajar sekolah",
        key="ss_input_box",
    )
    st.session_state["ss_query"] = query_val

    quick_samples = [
        ("Antariksa", "pesawat luar angkasa dan penelitian antariksa"),
        ("Etika Mesin", "aturan moral dan tanggung jawab penggunaan komputer serta mesin"),
        ("Riset Pelajar", "lomba karya ilmiah dan riset pelajar sekolah"),
        ("Teknologi Pangan", "mengolah dan mengawetkan hasil pertanian menjadi bahan konsumsi"),
        ("Sains Indonesia", "sains dan teknologi indonesia"),
    ]
    chip_cols = st.columns(len(quick_samples))
    for i, (label, q_text) in enumerate(quick_samples):
        if chip_cols[i].button(label, key=f"chip_{i}", use_container_width=True):
            st.session_state["ss_query"] = q_text
            st.rerun()

with col_right:
    img_markup = scene_img_html()
    if img_markup:
        st.markdown(img_markup, unsafe_allow_html=True)

st.divider()

tab_search, tab_compare, tab_eval = st.tabs(["Pencarian", "Bandingkan", "Evaluasi"])
active_query = st.session_state["ss_query"].strip()

with tab_search:
    c1, c2 = st.columns([3, 1])
    method_map = {
        "Semantic Search": "semantic",
        "Hybrid RRF": "hybrid",
        "BM25": "bm25",
        "TF-IDF": "tfidf",
    }
    selected_name = c1.radio("Pilih metode", list(method_map.keys()), horizontal=True, index=0)
    top_k = c2.selectbox("Tampilkan", [5, 8, 10], index=0)
    method_key = method_map[selected_name]

    if not active_query:
        st.info("Ketik minimal satu kata kunci untuk memulai pencarian.")
    else:
        results = engine.search(query=active_query, method=method_key, top_k=top_k)
        if not results:
            st.warning("Tidak ada dokumen yang cocok dengan query tersebut.")
        else:
            st.caption(f"Menampilkan {len(results)} hasil teratas ({selected_name}) untuk \"{active_query}\".")
            max_sc = max(r["score"] for r in results) if results else 1.0
            for rank, item in enumerate(results, start=1):
                render_card(rank, item, method_key, max_sc)

with tab_compare:
    if not active_query:
        st.info("Ketik minimal satu kata kunci untuk membandingkan metode.")
    else:
        order = [
            ("Semantic Search", "semantic"),
            ("Hybrid RRF", "hybrid"),
            ("BM25", "bm25"),
            ("TF-IDF", "tfidf"),
        ]
        all_results = {}
        counts = {}
        for _, mkey in order:
            items = engine.search(query=active_query, method=mkey, top_k=5)
            all_results[mkey] = items
            for it in items:
                counts[it["doc_id"]] = counts.get(it["doc_id"], 0) + 1

        grid = st.columns(2)
        for idx, (label, mkey) in enumerate(order):
            with grid[idx % 2]:
                st.markdown(f"#### {label}")
                for rank, it in enumerate(all_results[mkey], start=1):
                    cnt = counts[it["doc_id"]]
                    badge = f'<span class="ss-agree">Muncul di {cnt}/4 metode</span>' if cnt > 1 else ""
                    st.markdown(
                        f"""
                        <div class="ss-card" style="padding:12px 14px;margin-bottom:10px;">
                          <div class="ss-card-top">
                            <div class="ss-title" style="font-size:0.94rem;">{rank}. {html.escape(it['title'])}</div>
                            <div class="ss-id" style="color:#2E6B00;">{it['score']:.4f}</div>
                          </div>
                          <div class="ss-id">{html.escape(it['doc_id'])} {badge}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

with tab_eval:
    subset_map = {
        "Semua (15 query)": "eval_summary.csv",
        "Asli Tugas 2 (10)": "eval_summary_t2_subset.csv",
        "Parafrase (5)": "eval_summary_semantic_subset.csv",
    }
    choice = st.radio("Kelompok query", list(subset_map.keys()), horizontal=True, index=0)
    sum_path = OUTPUTS_DIR / subset_map[choice]
    if sum_path.exists():
        sdf = pd.read_csv(sum_path)
        cols = ["method", "precision@5", "recall@5", "mrr@5", "map@5", "recall@10", "map@10"]
        sdf_show = sdf[cols].copy()
        sdf_show["method"] = sdf_show["method"].map({
            "tfidf": "TF-IDF (VSM)",
            "bm25": "BM25",
            "semantic": "Semantic Search",
            "hybrid": "Hybrid RRF",
        })
        sdf_show.columns = ["Metode", "Precision@5", "Recall@5", "MRR@5", "MAP@5", "Recall@10", "MAP@10"]
        st.dataframe(sdf_show.round(4), use_container_width=True, hide_index=True)

        chart_df = sdf_show.set_index("Metode")[["MAP@5", "Recall@5", "Recall@10"]]
        st.bar_chart(chart_df, color=["#58CC02", "#1C7ED6", "#A678FF"])

    meta = engine.embedding_metadata
    st.caption(
        f"Dataset: {len(engine.collection)} dokumen Wikipedia Bahasa Indonesia | "
        f"Model: {meta.get('model_name')} ({meta.get('embedding_dim')} dimensi, batas {meta.get('max_seq_length')} token) | "
        f"Sistem menghitung kedekatan vektor dengan cosine similarity, bukan memahami makna seperti manusia."
    )
