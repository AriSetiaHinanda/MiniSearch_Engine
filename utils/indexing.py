"""
Inverted Index & IDF — sesuai Bagian 3-4 notebook asli.

Struktur inverted index di sini disederhanakan jadi {term: {doc_id: tf_raw}}
(tanpa daftar posisi per-kata) karena UI hanya butuh Document Frequency (df)
dan Term Frequency (tf) mentah per dokumen untuk ditampilkan.

Rumus IDF (SESUAI SOAL, TANPA "+1"):
    IDF(t) = log10(N / df(t))
"""

import math
from collections import defaultdict


def build_inverted_index(tokens_per_doc: list) -> dict:
    """
    tokens_per_doc: list token list per dokumen (index = doc_id)
    Returns: {term: {doc_id: tf_raw}}
    """
    inverted_index = defaultdict(dict)
    for doc_id, tokens in enumerate(tokens_per_doc):
        for term in tokens:
            inverted_index[term][doc_id] = inverted_index[term].get(doc_id, 0) + 1
    return dict(inverted_index)


def compute_idf(df_t: int, N: int) -> float:
    """IDF(t) = log10(N / df_t). Return 0 jika term tidak muncul di korpus."""
    if df_t <= 0:
        return 0.0
    return math.log10(N / df_t)
