# 🌱 GreenSearch 2.0 — Hybrid Search Engine

Upgrade UAS dari GreenSearch (UTS) — mesin pencari mini untuk topik **Green
Economy & Pembangunan Berkelanjutan di Indonesia**, kini membandingkan dua
sistem Temu Kembali Informasi secara langsung di satu aplikasi Streamlit.

## Dua Sistem

**A — Klasik (TF-IDF + Vector Space Model)**
- Preprocessing: case folding → hapus angka/tanda baca → stopword removal
  (Sastrawi) → stemming (Sastrawi).
- Pembobotan **manual** (tanpa `sklearn`): `TF = 1 + log10(tf)`,
  `IDF = log10(N/df)`, `w = TF x IDF`.
- Ranking: **Cosine Similarity** setelah normalisasi L2.

**B — Modern (Two-Stage Retrieval + Reranking)**
1. **Tahap 1 (Bi-Encoder):** `denaya/indoSBERT-large` meng-encode query &
   dokumen (memakai teks hasil preprocessing yang sama seperti sistem
   klasik) → cosine similarity → top-10 kandidat.
2. **Tahap 2 (Cross-Encoder):** `madebyaris/rerank-indonesia` menskor ulang
   tiap pasangan (query, dokumen) → digabung (fusion) dengan skor tahap 1:
   `skor_akhir = 0.8 x cross-encoder_norm + 0.2 x cosine_norm` (min-max
   normalized) → top-5 hasil akhir.

## Tab Aplikasi

| Tab | Isi |
|---|---|
| 🔎 Pencarian (Klasik) | Search box TF-IDF, highlight kata kunci, rincian pembobotan per dokumen |
| 🤖 Modern (Semantik) | Search box two-stage (bi-encoder → reranker), tabel skor tiap tahap |
| 📑 Inverted Index | Term → Df → posting list, bisa dicari |
| 🧮 Matriks TF-IDF | Matriks penuh TF-IDF, bisa difilter per kolom |
| ⚖️ Analisis Bobot (IDF) | Perhitungan IDF langkah-demi-langkah untuk 2 term pilihan |
| 🔬 Efek Normalisasi | Perbandingan dot-product mentah vs cosine similarity |
| 📐 Evaluasi | Precision/Recall/F/AP per query (klasik) **+ perbandingan MAP/MRR/NDCG ketiga sistem** |

## Cara Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tab **Klasik** langsung bisa dipakai. Untuk tab **Modern** dan bagian
**Perbandingan 3 Sistem** di tab Evaluasi, klik tombol **🔄 Muat Model
Semantik** di sidebar — model akan diunduh dari HuggingFace saat pertama
kali dipakai (butuh koneksi internet, sekali per sesi berkat
`st.cache_resource`).

## Struktur Proyek

```
greensearch_streamlit/
├── app.py
├── requirements.txt
├── data/Tugas P3 TKI.csv
└── utils/
    ├── preprocessing.py      # cleaning, tokenisasi, stopword, stemming
    ├── indexing.py            # inverted index + IDF manual
    ├── retrieval.py           # TF-IDF manual (numpy) + VSM + cosine
    ├── semantic_retrieval.py  # bi-encoder IndoSBERT (Tahap 1)
    ├── reranking.py           # cross-encoder + score fusion (Tahap 2)
    ├── evaluation.py          # ground truth + Precision/Recall/F/AP/MRR/NDCG
    └── data_loader.py         # load CSV + build engine klasik & semantik (cached)
```

## Ground Truth Evaluasi

2 query relevansi biner (ditentukan manual oleh kelompok):
- `"kebijakan ekonomi hijau indonesia"`
- `"pertanian berkelanjutan energi terbarukan"`
