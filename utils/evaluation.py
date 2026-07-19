"""
Evaluasi Sistem — Bagian 9-10 notebook asli (Precision, Recall, F-Measure,
Precision@K/Recall@K, Average Precision).

GROUND_TRUTH di bawah adalah hasil judgment manual kelompok (dipindahkan
langsung dari output notebook Tugas_Lanjutan_Mini_Search_Engine.ipynb, sel
33 & 34) — doc_id 0-based. Relevansi biner (1 = relevan, tidak dinilai
bertingkat), sesuai instruksi tugas 2c.
"""

# Doc_id 0-based (Dn di notebook = index n-1)
GROUND_TRUTH = {
    "kebijakan ekonomi hijau indonesia": {
        1, 6, 9, 11, 15, 19, 22, 23, 26, 34, 36, 43, 49,
    },
    "pertanian berkelanjutan energi terbarukan": {
        23, 24, 30, 33, 38, 39, 41, 44, 45, 48, 49,
    },
}


def evaluate_retrieval(results: list, ground_truth: set, top_k: int = 10) -> dict:
    """
    results: list of dict hasil search() (harus punya key 'doc_id'), urut ranking.
    Return dict: retrieved, relevant_total, TP, FP, FN, precision, recall,
    f_measure, true_positives, false_positives, false_negatives (set doc_id).
    """
    retrieved = set(r["doc_id"] for r in results[:top_k])

    TP = retrieved & ground_truth
    FP = retrieved - ground_truth
    FN = ground_truth - retrieved

    precision = len(TP) / len(retrieved) if retrieved else 0.0
    recall = len(TP) / len(ground_truth) if ground_truth else 0.0
    f_measure = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "retrieved": len(retrieved),
        "relevant_total": len(ground_truth),
        "TP": len(TP), "FP": len(FP), "FN": len(FN),
        "precision": precision, "recall": recall, "f_measure": f_measure,
        "true_positives": TP, "false_positives": FP, "false_negatives": FN,
    }


def precision_recall_at_k(results: list, ground_truth: set, max_k: int = 10):
    """List (k, P@k, R@k, F@k) untuk k=1..max_k."""
    rows = []
    for k in range(1, min(max_k, len(results)) + 1):
        retrieved_k = set(r["doc_id"] for r in results[:k])
        tp = len(retrieved_k & ground_truth)
        p = tp / k
        r_ = tp / len(ground_truth) if ground_truth else 0.0
        f = 2 * p * r_ / (p + r_) if (p + r_) > 0 else 0.0
        rows.append({"K": k, "P@K": p, "R@K": r_, "F@K": f})
    return rows


def average_precision(results: list, ground_truth: set) -> float:
    """AP = rata-rata Precision pada tiap posisi dokumen relevan ditemukan."""
    if not ground_truth:
        return 0.0
    num_relevant = 0
    sum_precision = 0.0
    for k, r in enumerate(results, start=1):
        if r["doc_id"] in ground_truth:
            num_relevant += 1
            sum_precision += num_relevant / k
    return sum_precision / len(ground_truth)


# ═══════════════════════════════════════════════════════════════════════
#  Perbandingan 3 sistem (Klasik vs Modern Tahap 1 vs Modern akhir)
#  Fungsi di bawah bekerja pada list doc_id (int) polos, bukan list dict
#  hasil search() -- supaya bisa dipakai untuk sistem klasik & sistem
#  modern (bi-encoder / bi-encoder+cross-encoder) dengan cara yang sama.
# ═══════════════════════════════════════════════════════════════════════

def ap_from_ids(ranked_ids: list, ground_truth: set) -> float:
    """Average Precision dari list doc_id polos (bukan list dict)."""
    if not ground_truth:
        return 0.0
    num_relevant = 0
    sum_precision = 0.0
    for k, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in ground_truth:
            num_relevant += 1
            sum_precision += num_relevant / k
    return sum_precision / len(ground_truth)


def rr_from_ids(ranked_ids: list, ground_truth: set) -> float:
    """Reciprocal Rank: 1/posisi dokumen relevan PERTAMA yang ditemukan."""
    for i, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in ground_truth:
            return 1.0 / i
    return 0.0


def ndcg_from_ids(ranked_ids: list, ground_truth: set, k: int = 5) -> float:
    """NDCG@k dengan relevansi biner (1 jika ada di ground truth, else 0)."""
    import math
    dcg = 0.0
    for i, doc_id in enumerate(ranked_ids[:k], start=1):
        rel = 1 if doc_id in ground_truth else 0
        dcg += rel / math.log2(i + 1)
    ideal_hits = min(len(ground_truth), k)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def precision_recall_f_from_ids(ranked_ids: list, ground_truth: set, k: int = 5):
    retrieved_k = set(ranked_ids[:k])
    tp = len(retrieved_k & ground_truth)
    precision = tp / k if k > 0 else 0.0
    recall = tp / len(ground_truth) if ground_truth else 0.0
    f = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f


def evaluate_query_ids(ranked_ids_top10: list, ground_truth: set) -> dict:
    """Hitung semua metrik untuk SATU query dari list doc_id (top-10)."""
    p5, r5, f5 = precision_recall_f_from_ids(ranked_ids_top10, ground_truth, k=5)
    return {
        "AP": ap_from_ids(ranked_ids_top10, ground_truth),
        "RR": rr_from_ids(ranked_ids_top10, ground_truth),
        "Precision@5": p5,
        "Recall@5": r5,
        "F-Measure@5": f5,
        "NDCG@5": ndcg_from_ids(ranked_ids_top10, ground_truth, k=5),
        "NDCG@10": ndcg_from_ids(ranked_ids_top10, ground_truth, k=10),
    }


def evaluate_system(rank_fn, ground_truth: dict = GROUND_TRUTH):
    """
    rank_fn(query, top_k) -> list doc_id (int), dipanggil untuk setiap query
    di ground_truth. Return (aggregate: dict rata-rata, per_query: list[dict]).
    """
    queries = list(ground_truth.keys())
    per_query = []
    for query in queries:
        ranked = rank_fn(query, 10)
        metrics = evaluate_query_ids(ranked, ground_truth[query])
        per_query.append({"Query": query, **metrics})

    aggregate = {
        col: sum(row[col] for row in per_query) / len(queries)
        for col in ["AP", "RR", "Precision@5", "Recall@5", "F-Measure@5", "NDCG@5", "NDCG@10"]
    }
    return aggregate, per_query
