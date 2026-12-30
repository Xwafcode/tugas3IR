# Tugas 3 Temu Kembali Informasi

Proyek ini merupakan lanjutan dari Tugas 1 dan Tugas 2 pada mata kuliah Temu Kembali Informasi. Sistem mengimplementasikan Semantic Search berbasis embedding Sentence Transformers, membandingkannya dengan metode klasik Tugas 2 (TF-IDF/VSM dan BM25), serta menambahkan pengayaan Opsi 1 berupa Hybrid Search (BM25 + Semantic Search menggunakan Reciprocal Rank Fusion / RRF).

## Struktur Folder

- `data/dataset_crawling_ir.csv` : koleksi 144 dokumen Wikipedia Bahasa Indonesia hasil crawling Tugas 1
- `data/doc_embeddings.npy` : hasil embedding vektor 144 x 384 (float32, ternormalisasi L2)
- `data/embedding_metadata.json` : metadata model, parameter, dan versi pustaka
- `evaluation/queries_t3.csv` : 15 query uji (10 query asli Tugas 2 dan 5 query semantik parafrase) beserta ground truth
- `src/` : modul preprocessing, inverted index, TF-IDF, BM25, Semantic Search, Hybrid RRF, metrik evaluasi, dan skrip eksperimen
- `outputs/` : tabel evaluasi (CSV), detail perbandingan (JSON), dan grafik analisis (PNG)
- `TUGAS3_NAWAF_433.ipynb` : notebook lengkap yang dapat dijalankan ulang
- `web_app.py` dan `static/` : prototipe web **SciSeek** bergaya playful taktil (FastAPI + HTML/CSS/JS + animasi)
- `app.py` : prototipe alternatif berbasis Streamlit
- `LAPORAN_TUGAS3_TKI.pdf` : laporan lengkap Tugas 3 dalam format PDF
- `PANDUAN_VIDEO_DEMO.md` : panduan alur perekaman video demonstrasi 5 sampai 7 menit

## Cara Menjalankan

Jalankan eksperimen dan pembuatan grafik:

```bash
python src/run_experiments.py
```

Jalankan prototipe web utama (FastAPI, buka `http://127.0.0.1:8000`):

```bash
python web_app.py
```

Jalankan prototipe alternatif Streamlit:

```bash
streamlit run app.py
```

Buka notebook:

```bash
jupyter notebook TUGAS3_NAWAF_433.ipynb
```

## Model dan Parameter Utama

- Model embedding: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Dimensi embedding: 384
- Panjang maksimum urutan token (`max_seq_length`): 128
- Normalisasi vektor: L2 (`normalize_embeddings=True`)
- Metode kemiripan: Cosine Similarity
- Parameter BM25: `k1 = 1.2`, `b = 0.75`
- Parameter Hybrid Search RRF: `k = 60`
