# Panduan Video Demonstrasi Tugas 3 (Durasi 5 sampai 7 Menit)

Panduan ini disusun sebagai acuan urutan penyampaian video demonstrasi untuk prototipe dan hasil eksperimen Tugas 3 Temu Kembali Informasi.

## Pembagian Waktu

### 1. Pembukaan dan Ringkasan Tugas (00:00 sampai 00:45)
- Perkenalkan nama, NIM, kelas, dan judul proyek Tugas 3.
- Jelaskan secara singkat bahwa Tugas 3 melanjutkan dataset 144 artikel Wikipedia Bahasa Indonesia dari Tugas 1 serta membandingkan metode klasik Tugas 2 (TF-IDF/VSM dan BM25) dengan Semantic Search berbasis Sentence Transformers.
- Sebutkan pengayaan yang dipilih, yaitu Opsi 1: Hybrid Search menggunakan Reciprocal Rank Fusion (RRF).

### 2. Penjelasan Dataset dan Notebook (00:45 sampai 02:00)
- Tampilkan notebook `TUGAS3_NAWAF_433.ipynb` bagian eksplorasi dataset.
- Tunjukkan bahwa dataset berisi 144 dokumen unik, tanpa nilai kosong, tanpa duplikasi konten, dan telah memenuhi batas minimal 100 dokumen.
- Tunjukkan bagian konfigurasi model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, dimensi vektor 384, normalisasi L2, dan `max_seq_length = 128`.
- Tekankan bahwa sistem bekerja dengan menghitung kedekatan representasi vektor menggunakan cosine similarity, bukan memahami makna seperti manusia.

### 3. Demonstrasi Prototipe Streamlit (02:00 sampai 04:45)
- Jalankan perintah `streamlit run app.py` di terminal hingga halaman terbuka di browser.
- Uji query pertama (contoh parafrase): `lomba karya ilmiah dan riset pelajar sekolah` pada mode **Perbandingan Metode**.
  - Tunjukkan bahwa Semantic Search menempatkan `D43` (OPSI) dan `D13` (OSN) di peringkat 1 dan 2, sedangkan TF-IDF dan BM25 gagal memasukkan `D13` ke lima teratas.
- Uji query kedua (contoh parafrase): `aturan moral dan tanggung jawab penggunaan komputer serta mesin`.
  - Tunjukkan bahwa Semantic Search dan Hybrid RRF menempatkan `D121` (Etika mesin) dan `D120` (Etika komputer) di peringkat 1 dan 2, mengungguli BM25 yang hanya menampilkan `D121` di Top-5.
- Uji query ketiga (contoh kata kunci spesifik): `kampus teknologi bandung` atau `universitas sains dan teknologi wuhan`.
  - Tunjukkan bahwa metode klasik (TF-IDF dan BM25) menempatkan dokumen target di peringkat 1, sedangkan Semantic Search menempatkannya di luar lima teratas, lalu Hybrid RRF berhasil menaikkan dokumen tersebut kembali ke Top-5.
- Sorot bagian cuplikan teks (snippet), skor kemiripan, dan tautan sumber Wikipedia yang membantu pengguna menilai relevansi hasil.

### 4. Hasil Evaluasi dan Analisis Singkat (04:45 sampai 06:15)
- Tampilkan grafik dan tabel evaluasi pada `LAPORAN_TUGAS3_TKI.pdf` atau notebook.
- Jelaskan perbandingan pada K=5 dan K=10 untuk keseluruhan 15 query, 10 query asli Tugas 2, dan 5 query semantik parafrase.
- Sampaikan bahwa tidak ada satu metode yang selalu unggul di semua jenis query: metode klasik lebih kuat pada kecocokan nama entitas spesifik, Semantic Search lebih kuat pada query parafrase, dan Hybrid RRF mencapai `Recall@10` tertinggi (`0.9867`) serta `Precision@10` tertinggi (`0.1667`) secara keseluruhan.

### 5. Penutup (06:15 sampai 06:45)
- Sampaikan kesimpulan singkat dan saran pengembangan ke depan (misalnya chunking dokumen panjang, penambahan ground truth dengan penilai ganda, dan uji coba model embedding Bahasa Indonesia yang lebih besar).
- Tutup video dengan salam penutup yang sopan.
