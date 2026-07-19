"""
Retrieval Semantik (Tahap 1, Sistem Modern) — bi-encoder.

Model: denaya/indoSBERT-large
Sama seperti pola proyek referensi (mini_search_tfidf): dokumen & query di-encode
memakai teks HASIL preprocessing yang SAMA dengan sistem klasik (bukan teks
mentah) — secara empiris terbukti lebih baik untuk model ini pada korpus kecil
berisi banyak istilah teknis/domain (Green Economy).
"""

import numpy as np
from utils.preprocessing import preprocess_text


def load_bi_encoder(model_name: str = "denaya/indoSBERT-large"):
    """Load bi-encoder SBERT. Diunduh dari HuggingFace saat pertama kali dipanggil
    (butuh koneksi internet), lalu di-cache lokal oleh library sentence-transformers."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def encode_corpus(model, texts: list) -> np.ndarray:
    """Encode daftar teks (sudah dipreprocess) jadi matrix embedding (n_docs, dim)."""
    return np.asarray(model.encode(list(texts)), dtype=float)


def rank_by_cosine(query_embedding: np.ndarray, doc_embeddings: np.ndarray, top_k: int = 10) -> list:
    """Ranking cosine similarity antara query dan seluruh dokumen.
    Return list (doc_id, score) terurut menurun, dibatasi top_k."""
    q = np.asarray(query_embedding, dtype=float)
    d = np.asarray(doc_embeddings, dtype=float)
    q_norm = q / (np.linalg.norm(q) + 1e-12)
    d_norm = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    scores = d_norm @ q_norm
    ranked_ids = np.argsort(-scores)[:top_k]
    return [(int(i), float(scores[i])) for i in ranked_ids]


def semantic_search(query: str, model, doc_embeddings: np.ndarray, top_k: int = 10) -> list:
    """Preprocess query (sama seperti dokumen) -> encode -> ranking cosine.
    Return list (doc_id, score)."""
    query_tokens = preprocess_text(query)
    query_text = " ".join(query_tokens) if query_tokens else query
    query_embedding = np.asarray(model.encode([query_text]), dtype=float)[0]
    return rank_by_cosine(query_embedding, doc_embeddings, top_k=top_k)
