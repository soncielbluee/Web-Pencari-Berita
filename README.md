# Kabar Cari: Semantic Search (Tugas 3 TKI)

Aplikasi Streamlit dari notebook `Tugas3_TKI_Semantic_Search.ipynb`.
Metode: **TF-IDF + cosine**, **BM25** (k1=1.2, b=0.75), **Semantic** (`intfloat/multilingual-e5-base`),
dan **Hybrid** (RRF BM25 + Semantic, k=60).

## Struktur folder

```
galaksi-search/
├── app.py                      # titik masuk, navigasi
├── requirements.txt
├── README.md
├── .streamlit/config.toml      # tema
├── data/                       # taruh dataset_crawling_ir.csv di sini
├── evaluation/                 # taruh lembar_penilaian.csv di sini
└── src/
    ├── preprocessing.py        # disalin apa adanya dari notebook
    ├── indexing.py             # disalin apa adanya dari notebook
    ├── tfidf_retrieval.py      # disalin apa adanya dari notebook
    ├── bm25.py                 # disalin apa adanya dari notebook
    ├── search.py               # chunking, embedding, RRF, metrik, pooling
    ├── state.py                # cache Streamlit
    ├── ui.py                   # tema terang, animasi, komponen HTML
    └── views/
        ├── __init__.py
        ├── beranda.py
        ├── pencarian.py
        ├── arena.py
        ├── bedah.py
        ├── peta.py
        └── evaluasi.py
```

## Menjalankan di komputer lokal

Butuh Python 3.10 sampai 3.13.

1. Buka terminal di folder `galaksi-search`.
2. Buat lingkungan virtual:

   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```
3. Pasang paket: `pip install -r requirements.txt`
4. Salin `dataset_crawling_ir.csv` ke folder `data/`.
   Kolom wajib: `doc_id`, `title`, `url`, `content`. Kolom `topic_category` dipakai untuk grafik dan warna.
5. Jalankan: `streamlit run app.py`, lalu buka http://localhost:8501

Jalankan dari folder `galaksi-search` agar tema di `.streamlit/config.toml` terbaca.

## Sebelum presentasi

- Pertama kali memakai Semantic, model diunduh dari Hugging Face (perlu internet) dan seluruh
  potongan di-embed. Di CPU ini bisa beberapa menit. Buka halaman **Pencarian** sekali sebelum tampil.
- Embedding disimpan di `data/chunk_embeddings.npy`, dengan sidik jarinya di
  `data/chunk_embeddings.meta.json`. Jika isi dataset berubah, embedding dihitung ulang otomatis.
- File `.npy` dari Colab tanpa file meta tidak dipakai; aplikasi menghitungnya sekali lagi.

## Evaluasi

Salin lembar yang sudah dinilai ke `evaluation/lembar_penilaian.csv`, atau unggah di halaman
**Evaluasi**. Lembar kosong (pooling Top-10, diacak) bisa dibuat di halaman yang sama.
Angka hanya dihitung bila semua baris berlabel 0 atau 1.

## Masalah umum

| Gejala | Solusi |
|---|---|
| "File dataset tidak ditemukan" | Letakkan CSV di `data/` atau unggah lewat halaman |
| "Model semantik tidak bisa disiapkan" | Cek internet dan `pip install sentence-transformers`; TF-IDF dan BM25 tetap jalan |
| Perubahan kode tidak terlihat | Hentikan (Ctrl+C) lalu jalankan ulang |
