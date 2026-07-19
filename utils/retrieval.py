"""
TF-IDF manual + Vector Space Model + Cosine Similarity — Bagian 4-5 notebook asli.
Semua dihitung manual dengan numpy (BUKAN sklearn TfidfVectorizer), sesuai
implementasi notebook aslinya.

Rumus:
    TF (Log Frequency) : TF(t,d) = 1 + log10(tf_raw)  jika tf_raw > 0, else 0
    IDF                 : IDF(t)  = log10(N / df(t))          (lihat indexing.py)
    TF-IDF              : w(t,d)  = TF(t,d) x IDF(t)
    Cosine Similarity   : CosSim(q,d) = (q . d) / (||q|| x ||d||)
"""

import math
import numpy as np
from collections import Counter

from utils.preprocessing import preprocess_text
from utils.indexing import compute_idf


def compute_log_tf_matrix(tokens_per_doc: list, vocabulary: list) -> np.ndarray:
    """Matrix (N_docs x V) — TF(t,d) = 1 + log10(count) jika count>0, else 0."""
    term_to_idx = {t: i for i, t in enumerate(vocabulary)}
    matrix = np.zeros((len(tokens_per_doc), len(vocabulary)))
    for doc_id, tokens in enumerate(tokens_per_doc):
        freq = Counter(tokens)
        for term, count in freq.items():
            if term in term_to_idx:
                matrix[doc_id, term_to_idx[term]] = 1 + math.log10(count)
    return matrix


def build_idf_vector(vocabulary: list, inverted_index: dict, N: int) -> np.ndarray:
    idf = np.zeros(len(vocabulary))
    for i, term in enumerate(vocabulary):
        df_t = len(inverted_index.get(term, {}))
        idf[i] = compute_idf(df_t, N)
    return idf


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Normalisasi L2 setiap baris vektor (dokumen atau query)."""
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    return matrix / norms


def query_to_vector(query_tokens: list, vocabulary: list, idf: np.ndarray) -> np.ndarray:
    """TF Log query x IDF korpus, TANPA normalisasi (dinormalisasi terpisah)."""
    term_to_idx = {t: i for i, t in enumerate(vocabulary)}
    freq = Counter(query_tokens)
    q_vec = np.zeros(len(vocabulary))
    for term, count in freq.items():
        if term in term_to_idx:
            idx = term_to_idx[term]
            q_vec[idx] = (1 + math.log10(count)) * idf[idx]
    return q_vec


def cosine_sim_manual(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def search(
    query: str,
    vocabulary: list,
    idf: np.ndarray,
    tfidf_matrix: np.ndarray,
    tfidf_normalized: np.ndarray,
    inverted_index: dict,
    df,
    N: int,
    top_k: int = 10,
) -> dict:
    """
    Jalankan pencarian penuh: preprocess query -> vektor -> cosine similarity
    -> ranking. Mengembalikan dict berisi token query dan list hasil.

    Tiap hasil: {rank, doc_id, score, original_text, weighting_rows}
    weighting_rows (untuk term yang ada di query): Term, Tf_raw, Tf_log, Df, Idf, Wdt
    """
    q_tokens = preprocess_text(query)
    if not q_tokens:
        return {"query_tokens": [], "results": []}

    q_vec_raw = query_to_vector(q_tokens, vocabulary, idf)
    q_vec_norm = l2_normalize(q_vec_raw.reshape(1, -1))[0]

    scores = tfidf_normalized @ q_vec_norm  # cosine sim karena keduanya sudah L2-normalized
    ranked = np.argsort(-scores)

    term_to_idx = {t: i for i, t in enumerate(vocabulary)}
    unique_q_terms = sorted(set(q_tokens))

    results = []
    for doc_id in ranked:
        doc_id = int(doc_id)
        score = float(scores[doc_id])
        if score <= 0:
            break
        if len(results) >= top_k:
            break

        weighting_rows = []
        for term in unique_q_terms:
            df_t = len(inverted_index.get(term, {}))
            tf_raw = inverted_index.get(term, {}).get(doc_id, 0)
            tf_log = (1 + math.log10(tf_raw)) if tf_raw > 0 else 0.0
            idf_val = compute_idf(df_t, N)
            wdt = tf_log * idf_val
            weighting_rows.append(
                {"Term": term, "Tf_raw": tf_raw, "Tf_log": tf_log,
                 "Df": df_t, "Idf": idf_val, "Wdt": wdt}
            )
        weighting_rows.sort(key=lambda r: r["Wdt"], reverse=True)

        results.append(
            {
                "rank": len(results) + 1,
                "doc_id": doc_id,
                "score": score,
                "original_text": df["Kalimat"].iloc[doc_id],
                "sumber": df["sumber"].iloc[doc_id] if "sumber" in df.columns else None,
                "weighting_rows": weighting_rows,
            }
        )

    return {"query_tokens": q_tokens, "results": results}


def search_without_normalization(
    query: str,
    vocabulary: list,
    idf: np.ndarray,
    tfidf_matrix: np.ndarray,
    df,
    top_k: int = 10,
) -> list:
    """Pencarian dengan dot product MENTAH, tanpa normalisasi L2 sama sekali.
    Dipakai untuk mendemonstrasikan bias panjang dokumen (Bagian 8 notebook)."""
    q_tokens = preprocess_text(query)
    if not q_tokens:
        return []

    q_vec = query_to_vector(q_tokens, vocabulary, idf)
    scores = tfidf_matrix @ q_vec  # dot product mentah, tidak dinormalisasi
    ranked = np.argsort(-scores)

    results = []
    for doc_id in ranked:
        doc_id = int(doc_id)
        score = float(scores[doc_id])
        if score <= 0:
            break
        if len(results) >= top_k:
            break
        results.append(
            {"rank": len(results) + 1, "doc_id": doc_id, "score": score,
             "original_text": df["Kalimat"].iloc[doc_id]}
        )
    return results
