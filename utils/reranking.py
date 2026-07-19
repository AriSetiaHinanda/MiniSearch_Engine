"""
Reranking + Score Fusion (Tahap 2, Sistem Modern) — cross-encoder.

Model: madebyaris/rerank-indonesia
Skor cross-encoder digabung (fusion) dengan skor cosine bi-encoder tahap 1,
alpha=0.8 (80% cross-encoder, 20% cosine bi-encoder) — sama seperti proyek
referensi (mini_search_tfidf).
"""

def load_cross_encoder(model_name: str = "madebyaris/rerank-indonesia"):
    """Load cross-encoder reranker. Diunduh dari HuggingFace saat pertama kali."""
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name)


def _minmax_normalize(values: list) -> list:
    """Skala nilai ke rentang [0, 1]. Jika semua nilai sama, kembalikan 0.5 (tidak ada sinyal)."""
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.5 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def fuse_rerank_with_details(query: str, candidates: list, doc_texts: list, model,
                              alpha: float = 0.8, top_k: int = 5) -> list:
    """
    candidates: list (doc_id, cosine_score) dari tahap retrieval bi-encoder.
    Return list of dict {doc_id, raw_cosine, raw_ce, norm_cosine, norm_ce,
    fused_score}, terurut menurun berdasarkan fused_score, dibatasi top_k.
    """
    if not candidates:
        return []
    candidate_ids = [doc_id for doc_id, _ in candidates]
    cosine_scores = [score for _, score in candidates]

    pairs = [(query, doc_texts[doc_id]) for doc_id in candidate_ids]
    ce_scores = [float(s) for s in model.predict(pairs)]

    norm_cosine = _minmax_normalize(cosine_scores)
    norm_ce = _minmax_normalize(ce_scores)
    fused = [alpha * ce + (1 - alpha) * cos for ce, cos in zip(norm_ce, norm_cosine)]

    rows = [
        {"doc_id": doc_id, "raw_cosine": raw_cos, "raw_ce": raw_ce,
         "norm_cosine": n_cos, "norm_ce": n_ce, "fused_score": fused_score}
        for doc_id, raw_cos, raw_ce, n_cos, n_ce, fused_score in zip(
            candidate_ids, cosine_scores, ce_scores, norm_cosine, norm_ce, fused
        )
    ]
    rows.sort(key=lambda r: r["fused_score"], reverse=True)
    return rows[:top_k]


def fuse_rerank(query: str, candidates: list, doc_texts: list, model,
                 alpha: float = 0.8, top_k: int = 5) -> list:
    """Return list (doc_id, fused_score) terurut menurun, dibatasi top_k."""
    rows = fuse_rerank_with_details(query, candidates, doc_texts, model, alpha, top_k)
    return [(row["doc_id"], row["fused_score"]) for row in rows]
