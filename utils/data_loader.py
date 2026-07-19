import os
import pandas as pd
import streamlit as st

from utils.preprocessing import clean_text, tokenize, remove_stopwords, stem_tokens
from utils.indexing import build_inverted_index
from utils.retrieval import compute_log_tf_matrix, build_idf_vector, l2_normalize
from utils.semantic_retrieval import load_bi_encoder, encode_corpus
from utils.reranking import load_cross_encoder

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "Tugas P3 TKI.csv")


def load_data() -> pd.DataFrame:
    df_raw = pd.read_csv(DATA_PATH, delimiter=";", encoding="utf-8-sig")
    df = df_raw[["Kalimat/Data", "Sumber Akses Link"]].rename(
        columns={"Kalimat/Data": "Kalimat", "Sumber Akses Link": "sumber"}
    )
    df = df.dropna(subset=["Kalimat"]).reset_index(drop=True)
    df["sumber"] = df["sumber"].astype(str)
    return df


@st.cache_resource(show_spinner="Membangun engine (cleaning, stemming, TF-IDF)...")
def initialize_engine():
    df = load_data()
    N = len(df)

    # --- Pipeline preprocessing per tahap (disimpan agar bisa ditampilkan di UI) ---
    df["cleaned"] = df["Kalimat"].apply(clean_text)
    df["tokens"] = df["cleaned"].apply(tokenize)
    df["tokens_no_sw"] = df["tokens"].apply(lambda t: remove_stopwords(t))
    df["tokens_stemmed"] = df["tokens_no_sw"].apply(stem_tokens)
    df["text_final"] = df["tokens_stemmed"].apply(lambda t: " ".join(t))

    tokens_per_doc = df["tokens_stemmed"].tolist()
    all_stemmed = [t for doc in tokens_per_doc for t in doc]
    vocabulary = sorted(set(all_stemmed))

    # --- Inverted Index & IDF ---
    inverted_index = build_inverted_index(tokens_per_doc)
    idf = build_idf_vector(vocabulary, inverted_index, N)

    # --- TF-IDF matrix (manual, log frequency) + normalisasi L2 ---
    tf_log_matrix = compute_log_tf_matrix(tokens_per_doc, vocabulary)
    tfidf_matrix = tf_log_matrix * idf  # broadcast per kolom
    tfidf_normalized = l2_normalize(tfidf_matrix)

    doc_lengths = df["tokens_stemmed"].apply(len).to_dict()

    return {
        "df": df,
        "N": N,
        "vocabulary": vocabulary,
        "inverted_index": inverted_index,
        "idf": idf,
        "tfidf_matrix": tfidf_matrix,
        "tfidf_normalized": tfidf_normalized,
        "doc_lengths": doc_lengths,
    }


@st.cache_resource(show_spinner="Mengunduh & memuat model IndoSBERT + reranker (sekali saja)...")
def initialize_semantic_engine(_df: pd.DataFrame):
    """
    Bangun engine Sistem Modern (Two-Stage Retrieval + Fusion):
      Tahap 1 - bi-encoder denaya/indoSBERT-large meng-encode dokumen & query
                (memakai teks HASIL preprocessing, sama seperti sistem klasik).
      Tahap 2 - cross-encoder madebyaris/rerank-indonesia menskor ulang kandidat,
                digabung (fusion, alpha=0.8) dengan skor cosine tahap 1.

    Dipisah dari initialize_engine() karena butuh koneksi internet & waktu
    unduh model saat pertama kali dipanggil - supaya tab Klasik tetap bisa
    dipakai tanpa harus menunggu model semantik selesai diunduh.
    """
    bi_encoder = load_bi_encoder("denaya/indoSBERT-large")
    cross_encoder = load_cross_encoder("madebyaris/rerank-indonesia")

    corpus_texts = _df["text_final"].tolist()
    doc_embeddings = encode_corpus(bi_encoder, corpus_texts)

    doc_texts_original = _df["Kalimat"].tolist()

    return {
        "bi_encoder": bi_encoder,
        "cross_encoder": cross_encoder,
        "doc_embeddings": doc_embeddings,
        "doc_texts_original": doc_texts_original,
    }
