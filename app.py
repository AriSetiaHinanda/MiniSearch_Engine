import re
import numpy as np
import pandas as pd
import streamlit as st

from utils.data_loader import initialize_engine, initialize_semantic_engine
from utils.preprocessing import preprocess_text
from utils.retrieval import search, search_without_normalization
from utils.semantic_retrieval import semantic_search
from utils.reranking import fuse_rerank_with_details
from utils.evaluation import (
    GROUND_TRUTH, evaluate_retrieval, precision_recall_at_k, average_precision,
    evaluate_system,
)

st.set_page_config(
    page_title="GreenSearch 2.0 — Hybrid Search Engine",
    page_icon="🌱",
    layout="wide",
)

st.markdown(
    """
    <style>
    .doc-card {
        border: 1px solid #d8e6d8; border-radius: 10px; padding: 14px 18px;
        margin-bottom: 10px; background-color: #fbfdfb;
    }
    .doc-score { color: #2e7d32; font-weight: 700; }
    mark { background-color: #c8f0c8; padding: 0 2px; border-radius: 3px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🌱 GreenSearch 2.0 — Hybrid Search Engine")
st.caption(
    "Perbandingan sistem **Klasik (TF-IDF + Vector Space Model)** vs "
    "**Modern (IndoSBERT bi-encoder + Cross-Encoder reranking)** untuk topik "
    "*Green Economy & Pembangunan Berkelanjutan di Indonesia* — 50 dokumen dari 4 jurnal."
)


engine = initialize_engine()
df = engine["df"]
N = engine["N"]
vocabulary = engine["vocabulary"]
inverted_index = engine["inverted_index"]
idf = engine["idf"]
tfidf_matrix = engine["tfidf_matrix"]
tfidf_normalized = engine["tfidf_normalized"]
doc_lengths = engine["doc_lengths"]


def highlight_terms(text: str, terms: list) -> str:
    if not terms:
        return text
    pattern = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    return re.sub(f"({pattern})", r"<mark>\1</mark>", text, flags=re.IGNORECASE)


def render_results(results: list, query_tokens: list, highlight_on: bool, show_weighting: bool):
    if not results:
        st.info("Tidak ada dokumen dengan skor relevansi > 0 untuk kueri ini.")
        return
    for r in results:
        text = r["original_text"]
        display_text = highlight_terms(text, query_tokens) if highlight_on else text
        st.markdown(
            f"""<div class="doc-card">
            <b>Rank {r['rank']} — D{r['doc_id']+1}</b>
            &nbsp;|&nbsp; <span class="doc-score">Skor: {r['score']:.4f}</span>
            &nbsp;|&nbsp; <span style="color:#777;">Sumber: {r.get('sumber','-')}</span>
            <p style="margin-top:8px;">{display_text}</p>
            </div>""",
            unsafe_allow_html=True,
        )
        if show_weighting and r["weighting_rows"]:
            with st.expander(f"Rincian pembobotan Tf-Idf untuk D{r['doc_id']+1}"):
                w_df = pd.DataFrame(r["weighting_rows"])
                st.dataframe(
                    w_df.style.format(
                        {"Tf_log": "{:.4f}", "Idf": "{:.4f}", "Wdt": "{:.4f}"}
                    ).background_gradient(subset=["Wdt"], cmap="Greens"),
                    width="stretch",
                    hide_index=True,
                )


# ── Sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Pengaturan Pencarian")
    top_k = st.slider("Top-K hasil", min_value=1, max_value=min(20, N), value=10)
    highlight_on = st.checkbox("Sorot kata kunci di teks dokumen", value=True)
    show_weighting = st.checkbox("Tampilkan rincian pembobotan Tf-Idf per hasil", value=True)
    st.divider()
    st.markdown("### ℹ️ Info Korpus")
    st.metric("Jumlah dokumen (N)", N)
    st.metric("Ukuran vocabulary", len(vocabulary))
    st.divider()
    st.markdown("### 🤖 Sistem Modern (Semantik)")
    st.caption(
        "Model IndoSBERT + Cross-Encoder diunduh dari HuggingFace saat pertama "
        "kali dipakai (butuh koneksi internet, ± beberapa menit)."
    )
    if st.button("🔄 Muat Model Semantik", width="stretch"):
        with st.spinner("Mengunduh & memuat denaya/indoSBERT-large + madebyaris/rerank-indonesia..."):
            st.session_state.semantic_engine = initialize_semantic_engine(df)
        st.success("Model semantik siap dipakai! Buka tab 🤖 Modern atau 📐 Evaluasi.")
    if "semantic_engine" in st.session_state:
        st.caption("✅ Model semantik sudah dimuat di sesi ini.")

semantic_engine = st.session_state.get("semantic_engine")

# ── Tabs ─────────────────────────────────────────────────────────────────
(
    tab_search, tab_modern, tab_index, tab_matrix, tab_bobot, tab_norm, tab_eval,
) = st.tabs(
    [
        "🔎 Pencarian (Klasik)", "🤖 Modern (Semantik)", "📑 Inverted Index", "🧮 Matriks TF-IDF",
        "⚖️ Analisis Bobot (IDF)", "🔬 Efek Normalisasi", "📐 Evaluasi",
    ]
)

# ============================================================ TAB PENCARIAN
with tab_search:
    with st.form("search_form"):
        query_input = st.text_input(
            "Masukkan kata kunci pencarian:",
            placeholder="mis. kebijakan ekonomi hijau indonesia",
        )
        submitted = st.form_submit_button("🔍 Cari Dokumen", type="primary", width="stretch")

    if submitted:
        if not query_input.strip():
            st.warning("Masukkan kata kunci terlebih dahulu.")
            st.session_state.active_query = None
        else:
            st.session_state.active_query = query_input.strip()

    active_query = st.session_state.get("active_query")

    st.markdown("**Coba kueri contoh dari notebook:**")
    ex_col1, ex_col2 = st.columns(2)
    if ex_col1.button("kebijakan ekonomi hijau indonesia", width="stretch"):
        st.session_state.active_query = "kebijakan ekonomi hijau indonesia"
        active_query = st.session_state.active_query
    if ex_col2.button("pertanian berkelanjutan energi terbarukan", width="stretch"):
        st.session_state.active_query = "pertanian berkelanjutan energi terbarukan"
        active_query = st.session_state.active_query

    if active_query:
        q_tokens_preview = preprocess_text(active_query)
        st.caption(
            f"Kueri: **{active_query}**  →  token setelah preprocessing: "
            f"**{q_tokens_preview if q_tokens_preview else '(kosong)'}**"
        )

        search_out = search(
            active_query, vocabulary, idf, tfidf_matrix, tfidf_normalized,
            inverted_index, df, N, top_k=top_k,
        )
        st.markdown(f"#### 📋 Top-{len(search_out['results'])} Dokumen Relevan")
        render_results(search_out["results"], search_out["query_tokens"], highlight_on, show_weighting)

        if active_query in GROUND_TRUTH:
            st.markdown("##### 📐 Evaluasi cepat (query ini ada di ground truth)")
            eval_r = evaluate_retrieval(search_out["results"], GROUND_TRUTH[active_query], top_k=top_k)
            c1, c2, c3 = st.columns(3)
            c1.metric("Precision", f"{eval_r['precision']:.4f}")
            c2.metric("Recall", f"{eval_r['recall']:.4f}")
            c3.metric("F-Measure", f"{eval_r['f_measure']:.4f}")
            st.caption(
                f"TP={eval_r['TP']}, FP={eval_r['FP']}, FN={eval_r['FN']} — "
                "lihat tab **Evaluasi** untuk rincian lengkap (per-dokumen, P@K/R@K, AP)."
            )
    else:
        st.info("Masukkan kueri atau klik salah satu contoh di atas untuk mulai mencari.")

# ============================================================ TAB MODERN (SEMANTIK)
with tab_modern:
    st.markdown("#### 🤖 Sistem Modern — Two-Stage Retrieval + Reranking")
    st.caption(
        "**Tahap 1:** bi-encoder `denaya/indoSBERT-large` meng-encode query & dokumen, "
        "diambil top-10 kandidat via cosine similarity.  "
        "**Tahap 2:** cross-encoder `madebyaris/rerank-indonesia` menskor ulang tiap "
        "kandidat, digabung (fusion) dengan skor tahap 1: "
        "`skor_akhir = 0.8 × cross-encoder + 0.2 × cosine` (keduanya dinormalisasi min-max)."
    )

    if semantic_engine is None:
        st.warning(
            "Model semantik belum dimuat. Klik tombol **🔄 Muat Model Semantik** di sidebar "
            "terlebih dahulu (butuh koneksi internet untuk mengunduh model saat pertama kali)."
        )
    else:
        bi_encoder = semantic_engine["bi_encoder"]
        cross_encoder = semantic_engine["cross_encoder"]
        doc_embeddings = semantic_engine["doc_embeddings"]
        doc_texts_original = semantic_engine["doc_texts_original"]

        with st.form("modern_search_form"):
            modern_query = st.text_input(
                "Masukkan kata kunci pencarian (sistem modern):",
                placeholder="mis. kebijakan ekonomi hijau indonesia",
                key="modern_query_input",
            )
            modern_submitted = st.form_submit_button("🤖 Cari (Semantik)", type="primary", width="stretch")

        if modern_submitted and modern_query.strip():
            st.session_state.active_modern_query = modern_query.strip()

        ex1, ex2 = st.columns(2)
        if ex1.button("kebijakan ekonomi hijau indonesia", key="ex_modern_1", width="stretch"):
            st.session_state.active_modern_query = "kebijakan ekonomi hijau indonesia"
        if ex2.button("pertanian berkelanjutan energi terbarukan", key="ex_modern_2", width="stretch"):
            st.session_state.active_modern_query = "pertanian berkelanjutan energi terbarukan"

        active_modern_query = st.session_state.get("active_modern_query")

        if active_modern_query:
            with st.spinner("Menjalankan retrieval semantik + reranking..."):
                stage1 = semantic_search(active_modern_query, bi_encoder, doc_embeddings, top_k=10)
                final_rows = fuse_rerank_with_details(
                    active_modern_query, stage1, doc_texts_original, cross_encoder,
                    alpha=0.8, top_k=5,
                )

            col_s1, col_s2 = st.columns([1, 1.4])
            with col_s1:
                st.markdown("##### Tahap 1 — Kandidat Bi-Encoder (top-10)")
                stage1_df = pd.DataFrame(
                    [{"Rank": i + 1, "Doc": f"D{doc_id+1}", "Cosine": round(score, 4)}
                     for i, (doc_id, score) in enumerate(stage1)]
                )
                st.dataframe(stage1_df, width="stretch", hide_index=True)

            with col_s2:
                st.markdown("##### Tahap 2 — Hasil Akhir Setelah Reranking (top-5)")
                final_display_df = pd.DataFrame(
                    [{"Rank": i + 1, "Doc": f"D{r['doc_id']+1}",
                      "Cosine (norm)": round(r["norm_cosine"], 4),
                      "Cross-Encoder (norm)": round(r["norm_ce"], 4),
                      "Skor Akhir": round(r["fused_score"], 4)}
                     for i, r in enumerate(final_rows)]
                )
                st.dataframe(
                    final_display_df.style.background_gradient(subset=["Skor Akhir"], cmap="Greens"),
                    width="stretch", hide_index=True,
                )

            st.markdown("##### 📋 Dokumen Hasil Akhir")
            q_tokens_modern = preprocess_text(active_modern_query)
            for i, r in enumerate(final_rows):
                text = doc_texts_original[r["doc_id"]]
                display_text = highlight_terms(text, q_tokens_modern) if highlight_on else text
                st.markdown(
                    f"""<div class="doc-card">
                    <b>Rank {i+1} — D{r['doc_id']+1}</b>
                    &nbsp;|&nbsp; <span class="doc-score">Skor Akhir: {r['fused_score']:.4f}</span>
                    &nbsp;|&nbsp; <span style="color:#777;">cosine={r['raw_cosine']:.4f}, cross-encoder={r['raw_ce']:.4f}</span>
                    <p style="margin-top:8px;">{display_text}</p>
                    </div>""",
                    unsafe_allow_html=True,
                )

            if active_modern_query in GROUND_TRUTH:
                gt = GROUND_TRUTH[active_modern_query]
                final_ids = [r["doc_id"] for r in final_rows]
                retrieved = set(final_ids)
                tp = len(retrieved & gt)
                precision = tp / len(retrieved) if retrieved else 0.0
                recall = tp / len(gt) if gt else 0.0
                f = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                st.markdown("##### 📐 Evaluasi cepat (query ini ada di ground truth)")
                c1, c2, c3 = st.columns(3)
                c1.metric("Precision@5", f"{precision:.4f}")
                c2.metric("Recall@5", f"{recall:.4f}")
                c3.metric("F-Measure@5", f"{f:.4f}")
                st.caption(
                    "Bandingkan dengan hasil sistem Klasik di tab **📐 Evaluasi** "
                    "(perbandingan MAP/MRR/NDCG ketiga sistem tersedia di sana)."
                )
        else:
            st.info("Masukkan kueri atau klik salah satu contoh di atas untuk mulai mencari.")

# ============================================================ TAB INVERTED INDEX
with tab_index:
    st.markdown("#### 📑 Inverted Index")
    st.caption(
        "Struktur inti IR: memetakan tiap term unik (hasil preprocessing) ke "
        "daftar dokumen yang mengandunginya beserta frekuensinya (posting list)."
    )
    index_search = st.text_input("Cari term...", key="index_search")

    rows = []
    for term in sorted(inverted_index.keys()):
        if index_search and index_search.lower() not in term.lower():
            continue
        postings = inverted_index[term]
        posting_str = ", ".join(f"D{doc_id+1}:{tf}" for doc_id, tf in sorted(postings.items()))
        rows.append({"Term": term, "Df": len(postings), "Posting List (doc:tf)": posting_str})

    st.caption(f"Menampilkan {len(rows)} dari {len(inverted_index)} term unik.")
    st.dataframe(
        pd.DataFrame(rows).style.background_gradient(subset=["Df"], cmap="Greens"),
        width="stretch", hide_index=True, height=480,
    )

# ============================================================ TAB MATRIKS TF-IDF
with tab_matrix:
    st.markdown("#### 🧮 Matriks TF-IDF (Log TF x IDF)")
    st.caption(
        "Matriks TF-IDF manual (TF Log Frequency x IDF) yang dipakai untuk cosine "
        "similarity. Baris = dokumen, kolom = term."
    )
    matrix_search = st.text_input("Cari term (kolom)...", key="matrix_search")
    cols = [t for t in vocabulary if matrix_search.lower() in t.lower()] if matrix_search else vocabulary

    st.caption(f"Menampilkan {len(cols)} dari {len(vocabulary)} term (kolom).")
    if cols:
        col_indices = [vocabulary.index(c) for c in cols]
        dense = tfidf_matrix[:, col_indices]
        matrix_df = pd.DataFrame(dense, columns=cols).round(4)
        matrix_df.insert(0, "Dokumen", [f"D{i+1}" for i in range(N)])
        st.dataframe(
            matrix_df.style.background_gradient(subset=cols, cmap="Greens"),
            width="stretch", hide_index=True, height=480,
        )
        nonzero = int((dense > 0).sum())
        total = dense.size
        st.caption(f"Sel non-zero: {nonzero}/{total} ({100*(1-nonzero/total):.1f}% sparsity)")
    else:
        st.info("Tidak ada term yang cocok.")

# ============================================================ TAB ANALISIS BOBOT (IDF)
with tab_bobot:
    st.markdown("#### ⚖️ Analisis Bobot IDF — Perbandingan Dua Kata Kunci")
    st.caption(
        "Pilih dua term untuk melihat perhitungan IDF langkah demi langkah, sesuai "
        "Tugas 2a: `IDF(t) = log10(N / df(t))`."
    )

    default1 = "ekonomi" if "ekonomi" in vocabulary else vocabulary[0]
    default2 = "fiskal" if "fiskal" in vocabulary else vocabulary[-1]
    c1, c2 = st.columns(2)
    term1 = c1.selectbox("Kata kunci 1", vocabulary, index=vocabulary.index(default1))
    term2 = c2.selectbox("Kata kunci 2", vocabulary, index=vocabulary.index(default2))

    def idf_breakdown(term):
        df_t = len(inverted_index.get(term, {}))
        ratio = N / df_t if df_t > 0 else float("inf")
        idf_val = np.log10(ratio) if df_t > 0 else 0.0
        return df_t, ratio, idf_val

    df1, ratio1, idf1 = idf_breakdown(term1)
    df2, ratio2, idf2 = idf_breakdown(term2)

    bc1, bc2 = st.columns(2)
    with bc1:
        st.markdown(f"**Kata kunci: `{term1}`**")
        st.write(f"1. df('{term1}') = **{df1}** dari N = {N} dokumen")
        st.write(f"2. N/df = {N}/{df1} = **{ratio1:.4f}**")
        st.write(f"3. IDF = log10({ratio1:.4f}) = **{idf1:.4f}**")
    with bc2:
        st.markdown(f"**Kata kunci: `{term2}`**")
        st.write(f"1. df('{term2}') = **{df2}** dari N = {N} dokumen")
        st.write(f"2. N/df = {N}/{df2} = **{ratio2:.4f}**")
        st.write(f"3. IDF = log10({ratio2:.4f}) = **{idf2:.4f}**")

    comp_df = pd.DataFrame(
        {"Parameter": ["N (total dokumen)", "df (jumlah dokumen)", "N/df", "IDF = log10(N/df)"],
         term1: [N, df1, round(ratio1, 4), round(idf1, 4)],
         term2: [N, df2, round(ratio2, 4), round(idf2, 4)]}
    )
    st.dataframe(comp_df, width="stretch", hide_index=True)

    lebih_langka = term1 if idf1 > idf2 else term2 if idf2 > idf1 else None
    if lebih_langka:
        st.success(
            f"**'{lebih_langka}'** memiliki IDF lebih tinggi → kata ini lebih LANGKA "
            "(df lebih kecil) sehingga lebih diskriminatif dalam membedakan dokumen. "
            "Kata yang muncul di banyak dokumen (df tinggi) punya IDF rendah karena "
            "kurang berguna sebagai pembeda antar dokumen — sesuai prinsip "
            "*'the rarer, the more informative'*."
        )

# ============================================================ TAB EFEK NORMALISASI
with tab_norm:
    st.markdown("#### 🔬 Efek Normalisasi (Cosine vs Dot Product Mentah)")
    st.caption(
        "Membandingkan hasil pencarian TANPA normalisasi (dot product mentah, bias "
        "terhadap panjang dokumen) dengan DENGAN normalisasi L2 (cosine similarity)."
    )
    norm_query = st.text_input(
        "Kueri untuk eksperimen normalisasi:",
        value="kebijakan ekonomi hijau indonesia",
        key="norm_query",
    )

    if norm_query.strip():
        no_norm_results = search_without_normalization(
            norm_query, vocabulary, idf, tfidf_matrix, df, top_k=10
        )
        with_norm_out = search(
            norm_query, vocabulary, idf, tfidf_matrix, tfidf_normalized,
            inverted_index, df, N, top_k=10,
        )
        with_norm_results = with_norm_out["results"]

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**❌ Tanpa Normalisasi (Dot Product)**")
            rows_a = [
                {"Rank": r["rank"], "Doc": f"D{r['doc_id']+1}",
                 "Panjang Dok (token)": doc_lengths.get(r["doc_id"], 0),
                 "Skor": round(r["score"], 4)}
                for r in no_norm_results
            ]
            st.dataframe(pd.DataFrame(rows_a), width="stretch", hide_index=True)
        with col_b:
            st.markdown("**✅ Dengan Normalisasi L2 (Cosine Similarity)**")
            rows_b = [
                {"Rank": r["rank"], "Doc": f"D{r['doc_id']+1}",
                 "Panjang Dok (token)": doc_lengths.get(r["doc_id"], 0),
                 "Skor": round(r["score"], 4)}
                for r in with_norm_results
            ]
            st.dataframe(pd.DataFrame(rows_b), width="stretch", hide_index=True)

        corr_data = pd.DataFrame(
            {"doc_id": range(N), "panjang": [doc_lengths.get(i, 0) for i in range(N)]}
        )
        no_norm_map = {r["doc_id"]: r["score"] for r in no_norm_results}
        norm_map = {r["doc_id"]: r["score"] for r in with_norm_results}
        corr_data["skor_tanpa_norm"] = corr_data["doc_id"].map(no_norm_map).fillna(0)
        corr_data["skor_dgn_norm"] = corr_data["doc_id"].map(norm_map).fillna(0)

        st.markdown("##### 📊 Korelasi Panjang Dokumen vs Skor")
        st.scatter_chart(corr_data, x="panjang", y=["skor_tanpa_norm", "skor_dgn_norm"])

        st.info(
            "**Kesimpulan:** Tanpa normalisasi, `Skor(q,d) = Σ TF-IDF(t,q) x TF-IDF(t,d)` "
            "— dokumen yang lebih PANJANG cenderung mengumpulkan skor lebih besar secara "
            "akumulatif, walau relevansinya per-kata belum tentu lebih tinggi. Cosine "
            "similarity membagi dengan `||q|| x ||d||` sehingga skor hanya bergantung "
            "pada SUDUT antar vektor (proporsi topik), bukan panjang dokumen — menjadikan "
            "perbandingan antar dokumen lebih adil."
        )

# ============================================================ TAB EVALUASI
with tab_eval:
    st.markdown("#### 📐 Evaluasi Sistem — Precision, Recall, F-Measure")
    st.caption(
        f"Dihitung terhadap {len(GROUND_TRUTH)} query ground-truth (relevansi biner, "
        "ditentukan manual oleh kelompok berdasarkan pembacaan isi dokumen)."
    )

    per_query_metrics = []
    for query, gt in GROUND_TRUTH.items():
        out = search(query, vocabulary, idf, tfidf_matrix, tfidf_normalized,
                      inverted_index, df, N, top_k=10)
        results = out["results"]
        ev = evaluate_retrieval(results, gt, top_k=10)
        ap = average_precision(results, gt)
        per_query_metrics.append({"Query": query, **ev, "AP": ap})

    summary_df = pd.DataFrame(
        [
            {"Query": m["Query"], "Retrieved": m["retrieved"], "Ground Truth": m["relevant_total"],
             "TP": m["TP"], "FP": m["FP"], "FN": m["FN"],
             "Precision": m["precision"], "Recall": m["recall"],
             "F-Measure": m["f_measure"], "AP": m["AP"]}
            for m in per_query_metrics
        ]
    )
    st.dataframe(
        summary_df.style.format(
            {"Precision": "{:.4f}", "Recall": "{:.4f}", "F-Measure": "{:.4f}", "AP": "{:.4f}"}
        ).background_gradient(subset=["Precision", "Recall", "F-Measure", "AP"], cmap="Greens"),
        width="stretch", hide_index=True,
    )

    avg_row = {
        "Precision": summary_df["Precision"].mean(),
        "Recall": summary_df["Recall"].mean(),
        "F-Measure": summary_df["F-Measure"].mean(),
        "AP (≈MAP)": summary_df["AP"].mean(),
    }
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rata-rata Precision", f"{avg_row['Precision']:.4f}")
    m2.metric("Rata-rata Recall", f"{avg_row['Recall']:.4f}")
    m3.metric("Rata-rata F-Measure", f"{avg_row['F-Measure']:.4f}")
    m4.metric("MAP (rata-rata AP)", f"{avg_row['AP (≈MAP)']:.4f}")

    st.bar_chart(summary_df.set_index("Query")[["Precision", "Recall", "F-Measure", "AP"]])

    st.markdown("##### 🔍 Detail Per-Query (TP / FP / FN & Precision-Recall@K)")
    eval_tabs = st.tabs([f"Query {i+1}" for i in range(len(per_query_metrics))])
    for tab, m in zip(eval_tabs, per_query_metrics):
        with tab:
            st.caption(f"**Kueri:** {m['Query']}")
            out = search(m["Query"], vocabulary, idf, tfidf_matrix, tfidf_normalized,
                         inverted_index, df, N, top_k=10)
            results = out["results"]
            gt = GROUND_TRUTH[m["Query"]]

            c1, c2, c3 = st.columns(3)
            c1.metric("Precision", f"{m['precision']:.4f}")
            c2.metric("Recall", f"{m['recall']:.4f}")
            c3.metric("F-Measure", f"{m['f_measure']:.4f}")

            colr1, colr2, colr3 = st.columns(3)
            with colr1:
                st.markdown("**✅ True Positive**")
                for r in results:
                    if r["doc_id"] in m["true_positives"]:
                        st.write(f"D{r['doc_id']+1} (skor={r['score']:.4f})")
            with colr2:
                st.markdown("**❌ False Positive**")
                if m["false_positives"]:
                    for r in results:
                        if r["doc_id"] in m["false_positives"]:
                            st.write(f"D{r['doc_id']+1} (skor={r['score']:.4f})")
                else:
                    st.write("Tidak ada.")
            with colr3:
                st.markdown("**⚠️ False Negative**")
                if m["false_negatives"]:
                    for doc_id in sorted(m["false_negatives"]):
                        st.write(f"D{doc_id+1}")
                else:
                    st.write("Tidak ada.")

            pr_rows = precision_recall_at_k(results, gt, max_k=10)
            st.markdown("**Precision & Recall pada berbagai cut-off K**")
            st.dataframe(
                pd.DataFrame(pr_rows).style.format({"P@K": "{:.4f}", "R@K": "{:.4f}", "F@K": "{:.4f}"}),
                width="stretch", hide_index=True,
            )
            st.line_chart(pd.DataFrame(pr_rows).set_index("K")[["P@K", "R@K"]])

    st.divider()
    st.markdown("#### 🆚 Perbandingan 3 Sistem: Klasik vs Modern")
    st.caption(
        "Membandingkan **Klasik (TF-IDF)** dengan **Modern Tahap-1 saja (bi-encoder)** "
        "dan **Modern Lengkap (bi-encoder + cross-encoder reranking)** — untuk memisahkan "
        "kontribusi retrieval semantik murni vs efek tambahan dari reranking."
    )

    if semantic_engine is None:
        st.warning(
            "Klik **🔄 Muat Model Semantik** di sidebar untuk mengaktifkan perbandingan "
            "3 sistem (butuh model IndoSBERT + reranker)."
        )
    else:
        bi_encoder = semantic_engine["bi_encoder"]
        cross_encoder = semantic_engine["cross_encoder"]
        doc_embeddings = semantic_engine["doc_embeddings"]
        doc_texts_original = semantic_engine["doc_texts_original"]

        def rank_classic(query, top_k):
            out = search(query, vocabulary, idf, tfidf_matrix, tfidf_normalized,
                          inverted_index, df, N, top_k=top_k)
            return [r["doc_id"] for r in out["results"]]

        def rank_stage1_only(query, top_k):
            stage1 = semantic_search(query, bi_encoder, doc_embeddings, top_k=top_k)
            return [doc_id for doc_id, _ in stage1]

        def rank_modern_final(query, top_k):
            stage1 = semantic_search(query, bi_encoder, doc_embeddings, top_k=10)
            final_rows = fuse_rerank_with_details(
                query, stage1, doc_texts_original, cross_encoder, alpha=0.8, top_k=top_k
            )
            return [r["doc_id"] for r in final_rows]

        with st.spinner("Menghitung metrik untuk ketiga sistem..."):
            agg_classic, _ = evaluate_system(rank_classic)
            agg_stage1, _ = evaluate_system(rank_stage1_only)
            agg_modern, _ = evaluate_system(rank_modern_final)

        compare_df = pd.DataFrame(
            [
                {"Sistem": "Klasik (TF-IDF)", **agg_classic},
                {"Sistem": "Modern Tahap-1 (Bi-Encoder saja)", **agg_stage1},
                {"Sistem": "Modern Lengkap (+Cross-Encoder)", **agg_modern},
            ]
        ).set_index("Sistem")

        st.dataframe(
            compare_df.style.format("{:.4f}").background_gradient(cmap="Greens", axis=0),
            width="stretch",
        )
        st.caption(
            "**AP** (Average Precision, rata-rata antar query ≈ MAP) • **RR** = Reciprocal "
            "Rank (1/posisi dokumen relevan pertama) • **NDCG@k** = kualitas urutan ranking "
            "dengan bobot posisi (relevansi biner)."
        )
        st.bar_chart(compare_df[["AP", "RR", "NDCG@5"]])
