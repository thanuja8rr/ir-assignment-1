"""End-to-End Information Retrieval System — Streamlit Front End
BITS Pilani WILP | Information Retrieval (AIMLCZG537 / DSECLZG537) Assignment 1
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from file_parsers import DocumentRecord, parse_uploaded_files
from ir_indexes import (
    build_phrase_indexes,
    extract_token_context,
    find_biword_false_positives,
    suggest_sample_phrases,
)
from ir_preprocessing import (
    PreprocessConfig,
    build_inverted_index,
    compare_stemming_vs_lemmatization,
    preprocess_text,
    tfidf_search,
    trace_preprocessing,
)
from ir_tolerant import (
    TolerantRetrievalEngine,
    build_tolerant_queries,
    levenshtein_distance,
    levenshtein_matrix,
    run_tolerant_experiments,
    soundex_code,
)
from ir_trees import benchmark_tree_queries, build_dictionary_trees

st.set_page_config(
    page_title="End-to-End Information Retrieval System",
    page_icon=":material/search:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _corpus_fingerprint(docs: list[DocumentRecord]) -> str:
    h = hashlib.sha256()
    for d in docs:
        h.update(f"{d.doc_id}:{d.filename}:{len(d.text)}:".encode("utf-8"))
    return h.hexdigest()[:16]


@st.cache_data(max_entries=16, show_spinner=False)
def _cached_inverted_index(
    _docs: list[DocumentRecord],
    corpus_key: str,
    lowercase: bool,
    remove_stopwords: bool,
    hyphen_mode: str,
    norm_mode: str,
):
    cfg = PreprocessConfig(
        lowercase=lowercase,
        remove_stopwords=remove_stopwords,
        hyphen_mode=hyphen_mode,
        norm_mode=norm_mode,
    )
    return build_inverted_index(_docs, cfg)


@st.cache_data(max_entries=8, show_spinner=False)
def _cached_stem_vs_lemma(
    _docs: list[DocumentRecord],
    corpus_key: str,
    custom_queries_tuple: tuple[str, ...],
):
    queries = list(custom_queries_tuple) if custom_queries_tuple else None
    return compare_stemming_vs_lemmatization(_docs, custom_queries=queries, top_k=5)


@st.cache_data(max_entries=16, show_spinner=False)
def _cached_phrase_indexes(
    _docs: list[DocumentRecord],
    corpus_key: str,
    lowercase: bool,
    remove_stopwords: bool,
    hyphen_mode: str,
    norm_mode: str,
):
    cfg = PreprocessConfig(
        lowercase=lowercase,
        remove_stopwords=remove_stopwords,
        hyphen_mode=hyphen_mode,
        norm_mode=norm_mode,
    )
    return build_phrase_indexes(_docs, cfg)


@st.cache_data(max_entries=16, show_spinner=False)
def _cached_tolerant_engine(
    _docs: list[DocumentRecord],
    corpus_key: str,
    lowercase: bool,
    remove_stopwords: bool,
    hyphen_mode: str,
    k_val: int,
):
    # Tolerant retrieval works best on un-stemmed/un-lemmatized surface tokens
    cfg = PreprocessConfig(
        lowercase=lowercase,
        remove_stopwords=remove_stopwords,
        hyphen_mode=hyphen_mode,
        norm_mode="none",
    )
    idx = build_inverted_index(_docs, cfg)
    return TolerantRetrievalEngine.from_index(idx, k=k_val)


def _default_e2e_query(index) -> str:
    if {"information", "retrieval", "inverted", "index"} <= set(index.postings.keys()):
        return "information retrieval inverted index"
    ranked = sorted(
        ((t, len(d)) for t, d in index.postings.items() if t.isalpha() and len(t) >= 4),
        key=lambda x: (-x[1], x[0]),
    )
    return " ".join(t for t, _ in ranked[:3]) or "search"


def _default_tree_queries(index) -> list[str]:
    ir_defaults = [
        "index",
        "retrieval",
        "algorithm",
        "information retrieval",
        "machine learning",
        "binary search tree",
        "positional",
        "soundex",
        "levenshtein",
        "quantumteleportation",
    ]
    if {"index", "retrieval", "algorithm"} <= set(index.postings.keys()):
        return ir_defaults
    terms = [
        t
        for t, _ in sorted(
            ((t, len(d)) for t, d in index.postings.items() if t.isalpha() and len(t) >= 3),
            key=lambda x: (-x[1], x[0]),
        )
    ]
    if not terms:
        return ["quantumteleportation"]
    chosen: list[str] = []
    # Pick high, mid, and low frequency terms + 2-word combinations
    indices = sorted({0, len(terms) // 6, len(terms) // 3, len(terms) // 2, (2 * len(terms)) // 3, (5 * len(terms)) // 6, len(terms) - 1})
    for idx_i in indices:
        if 0 <= idx_i < len(terms):
            chosen.append(terms[idx_i])
    if len(terms) >= 2:
        chosen.append(f"{terms[0]} {terms[1]}")
    if len(terms) >= 4:
        chosen.append(f"{terms[2]} {terms[3]}")
    chosen.append("quantumteleportation")
    return chosen[:10]


# ---------------------------------------------------------------------------
# Sidebar: Dataset upload & global preprocessing configuration
# ---------------------------------------------------------------------------
if "uploader_nonce" not in st.session_state:
    st.session_state["uploader_nonce"] = 0
if "uploaded_file_blobs" not in st.session_state:
    st.session_state["uploaded_file_blobs"] = []

UPLOAD_TYPES = ["txt", "pdf", "docx", "xlsx", "csv", "tsv", "md", "json", "html", "htm", "xml", "log", "zip"]
sidebar_uploader_key = f"corpus_uploader_sidebar_{st.session_state['uploader_nonce']}"
main_uploader_key = f"corpus_uploader_main_{st.session_state['uploader_nonce']}"
welcome_uploader_key = f"corpus_uploader_welcome_{st.session_state['uploader_nonce']}"

with st.sidebar:
    st.header("Dataset & pipeline", anchor=False)
    uploaded_sidebar = st.file_uploader(
        "Upload dataset or document collection",
        type=UPLOAD_TYPES,
        accept_multiple_files=True,
        key=sidebar_uploader_key,
        help="Upload multiple documents (.txt, .pdf, .docx, .xlsx, .csv, .md, .json), a .zip archive, or a multi-row CSV/Excel/JSON dataset.",
    )
    tabular_mode = st.selectbox(
        "Tabular dataset parsing (CSV/XLSX/JSON)",
        options=["auto", "per_row", "per_file"],
        index=0,
        key="opt_tabular_mode",
        help="auto: splits single multi-row CSV/XLSX/JSON (>=10 rows) into 1 doc per row; per_row: always 1 doc per row; per_file: always 1 doc per file.",
    )

    st.divider()
    st.subheader("Global preprocessing options", anchor=False)
    opt_lowercase = st.checkbox("Lowercasing", value=True, key="opt_lower")
    opt_stopwords = st.checkbox("Stop word removal", value=True, key="opt_stop")
    opt_hyphen = st.selectbox(
        "Hyphen handling",
        options=["split", "join", "keep", "both"],
        index=0,
        key="opt_hyphen",
        help="split: 'real-time' -> 'real', 'time'; join: 'realtime'; keep: 'real-time'; both: keeps joined + split.",
    )
    opt_norm = st.selectbox(
        "Morphological normalization",
        options=["lemmatize", "stem", "none", "both"],
        index=0,
        key="opt_norm",
        help="Choose Lemmatization, Porter Stemming, None, or Both.",
    )

def _upload_sig(files) -> tuple[tuple[str, int], ...]:
    return tuple((f.name, f.size) for f in files) if files else ()


for _sig_key in ("sig_sidebar", "sig_main", "sig_welcome"):
    if _sig_key not in st.session_state:
        st.session_state[_sig_key] = ()

uploaded_main = st.session_state.get(main_uploader_key)
uploaded_welcome = st.session_state.get(welcome_uploader_key)

sig_sb = _upload_sig(uploaded_sidebar)
sig_mn = _upload_sig(uploaded_main)
sig_wl = _upload_sig(uploaded_welcome)

if sig_sb != st.session_state["sig_sidebar"]:
    st.session_state["sig_sidebar"] = sig_sb
    if uploaded_sidebar:
        st.session_state["uploaded_file_blobs"] = [(f.name, f.getvalue()) for f in uploaded_sidebar]
    elif not uploaded_main and not uploaded_welcome:
        st.session_state["uploaded_file_blobs"] = []
elif sig_mn != st.session_state["sig_main"]:
    st.session_state["sig_main"] = sig_mn
    if uploaded_main:
        st.session_state["uploaded_file_blobs"] = [(f.name, f.getvalue()) for f in uploaded_main]
    elif not uploaded_sidebar and not uploaded_welcome:
        st.session_state["uploaded_file_blobs"] = []
elif sig_wl != st.session_state["sig_welcome"]:
    st.session_state["sig_welcome"] = sig_wl
    if uploaded_welcome:
        st.session_state["uploaded_file_blobs"] = [(f.name, f.getvalue()) for f in uploaded_welcome]

file_blobs: list[tuple[str, bytes]] = st.session_state["uploaded_file_blobs"]
active_docs = parse_uploaded_files(file_blobs, tabular_mode=tabular_mode) if file_blobs else []
dataset_source = f"Uploaded dataset ({len(active_docs)} documents)" if active_docs else "No dataset uploaded"

with st.sidebar:
    st.caption(f"Active source: **{dataset_source}**")
    if file_blobs and st.button(
        "Clear uploaded dataset",
        icon=":material/delete_sweep:",
        key="clear_uploaded_btn",
        width="stretch",
    ):
        st.session_state["uploaded_file_blobs"] = []
        st.session_state["sig_sidebar"] = ()
        st.session_state["sig_main"] = ()
        st.session_state["sig_welcome"] = ()
        st.session_state["uploader_nonce"] += 1
        st.rerun()

# Build active config & cached index
active_config = PreprocessConfig(
    lowercase=opt_lowercase,
    remove_stopwords=opt_stopwords,
    hyphen_mode=opt_hyphen,
    norm_mode=opt_norm,
)

if not active_docs:
    st.title("End-to-end Information Retrieval system", anchor=False)
    st.caption(
        "BITS Pilani WILP (AIMLCZG537 / DSECLZG537) — Upload your dataset or document collection "
        "to run preprocessing, stemming vs lemmatization, biword vs positional phrase search, "
        "BST vs B-Tree dictionary indexing, and tolerant retrieval."
    )
    with st.container(border=True):
        st.subheader("Upload your dataset to begin", anchor=False)
        if file_blobs:
            st.error("No readable text could be extracted from the uploaded files. Please upload supported files containing text.")
        else:
            st.info(
                "Supported inputs: multiple files (`.txt`, `.pdf`, `.docx`, `.xlsx`, `.csv`, `.tsv`, `.md`, `.json`, `.html`, `.xml`), "
                "a `.zip` archive of documents, or a multi-row `.csv` / `.xlsx` / `.json` dataset."
            )
        st.file_uploader(
            "Select or drag-and-drop dataset files",
            type=UPLOAD_TYPES,
            accept_multiple_files=True,
            key=welcome_uploader_key,
        )
    st.stop()

corpus_key = _corpus_fingerprint(active_docs)
docs_by_id = {d.doc_id: d for d in active_docs}
active_index = _cached_inverted_index(
    active_docs,
    corpus_key,
    opt_lowercase,
    opt_stopwords,
    opt_hyphen,
    opt_norm,
)

# ---------------------------------------------------------------------------
# App Header & KPI Strip
# ---------------------------------------------------------------------------
st.title("End-to-end Information Retrieval system", anchor=False)
st.caption(
    "BITS Pilani WILP (AIMLCZG537 / DSECLZG537) — Interactive preprocessing, "
    "stemming vs lemmatization, biword vs positional phrase search, BST vs B-Tree dictionary indexing, "
    "and tolerant retrieval."
)

total_words = sum(len(d.text.split()) for d in active_docs)
total_kb = sum(d.size_bytes for d in active_docs) / 1024.0
format_counts = Counter(d.file_type for d in active_docs)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Documents loaded", len(active_docs), delta=">= 50 satisfied" if len(active_docs) >= 50 else "< 50 docs")
k2.metric("File formats", len(format_counts))
k3.metric("Raw words", f"{total_words:,}")
k4.metric("Index vocabulary", f"{active_index.vocab_size:,}")
k5.metric("Corpus size", f"{total_kb:.1f} KB")

# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_workflow, tab_preproc, tab_phrase, tab_trees, tab_tolerant, tab_inference = st.tabs(
    [
        ":material/folder_open: Dataset & End-to-End Search",
        ":material/tune: Preprocessing & Stem vs Lemma",
        ":material/format_quote: Phrase Queries (Biword vs Positional)",
        ":material/account_tree: Dictionary Search (BST vs B-Tree)",
        ":material/spellcheck: Tolerant Retrieval",
        ":material/insights: Inference & Discussion",
    ]
)

# ===========================================================================
# TAB 1: Dataset Viewer & End-to-End Search Workflow (Task A)
# ===========================================================================
with tab_workflow:
    with st.expander(
        f"Upload or replace dataset — Active: {dataset_source}",
        expanded=False,
        icon=":material/upload_file:",
    ):
        up_c1, up_c2 = st.columns([3, 1], gap="medium")
        with up_c1:
            st.file_uploader(
                "Upload new dataset files (.txt, .pdf, .docx, .xlsx, .csv, .tsv, .md, .json, .html, .xml, .zip)",
                type=UPLOAD_TYPES,
                accept_multiple_files=True,
                key=main_uploader_key,
                help="Drag and drop multiple documents, a .zip archive, or a multi-row CSV/Excel/JSON dataset.",
            )
        with up_c2:
            if st.button(
                "Clear uploaded dataset",
                icon=":material/delete_sweep:",
                key="main_clear_dataset_btn",
                width="stretch",
            ):
                st.session_state["uploaded_file_blobs"] = []
                st.session_state["sig_sidebar"] = ()
                st.session_state["sig_main"] = ()
                st.session_state["sig_welcome"] = ()
                st.session_state["uploader_nonce"] += 1
                st.rerun()

    st.subheader("Document collection explorer", anchor=False)

    col_chart, col_table = st.columns([1, 2], gap="medium")
    with col_chart:
        with st.container(border=True):
            st.markdown("**Distribution by file format**")
            fmt_df = pd.DataFrame(
                [{"Format": k, "Documents": v} for k, v in sorted(format_counts.items())]
            )
            chart = (
                alt.Chart(fmt_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Format:N", sort="-y"),
                    y=alt.Y("Documents:Q"),
                    color=alt.Color("Format:N", legend=None),
                    tooltip=["Format", "Documents"],
                )
                .properties(height=230)
            )
            st.altair_chart(chart, width="stretch")

    with col_table:
        with st.container(border=True):
            f_col1, f_col2 = st.columns([1, 2])
            selected_types = f_col1.multiselect(
                "Filter file types",
                options=sorted(format_counts.keys()),
                default=sorted(format_counts.keys()),
                key="doc_type_filter",
            )
            doc_filter_text = f_col2.text_input(
                "Filter documents by title or filename",
                placeholder="Type keyword (e.g., neural, btree, doc_16)...",
                key="doc_text_filter",
            )

            doc_rows = [
                {
                    "Doc ID": d.doc_id,
                    "Filename": d.filename,
                    "Type": d.file_type,
                    "Title": d.title,
                    "Words": len(d.text.split()),
                    "Tokens (Processed)": active_index.doc_lengths.get(d.doc_id, 0),
                    "Size (B)": d.size_bytes,
                }
                for d in active_docs
                if d.file_type in selected_types
                and (
                    not doc_filter_text.strip()
                    or doc_filter_text.lower() in d.filename.lower()
                    or doc_filter_text.lower() in d.title.lower()
                )
            ]
            st.dataframe(pd.DataFrame(doc_rows), width="stretch", height=220, hide_index=True)

    with st.expander("Inspect full document content", expanded=False):
        doc_choices = {f"Doc {d.doc_id}: {d.filename} ({d.file_type})": d.doc_id for d in active_docs}
        chosen_label = st.selectbox("Select document to view", list(doc_choices.keys()), key="inspect_doc_select")
        chosen_doc = docs_by_id[doc_choices[chosen_label]]
        st.markdown(f"**Title:** {chosen_doc.title}")
        st.text_area("Extracted document text", value=chosen_doc.text, height=160, disabled=True, key="inspect_doc_area")

    st.divider()
    st.subheader("Interactive end-to-end search", anchor=False)
    with st.container(border=True):
        with st.form("e2e_search_form", border=False):
            sc1, sc2, sc3 = st.columns([3, 2, 1])
            user_query = sc1.text_input(
                "Enter search query",
                value=_default_e2e_query(active_index),
                key=f"e2e_query_input_{corpus_key}",
            )
            retrieval_mode = sc2.selectbox(
                "Retrieval model",
                options=[
                    "TF-IDF Vector Space",
                    "Boolean AND (Inverted Index)",
                    "Positional Exact Phrase",
                    "Biword Phrase",
                    "Tolerant Spelling + Retrieval",
                ],
                key="e2e_retrieval_mode",
            )
            top_k_val = sc3.number_input(
                "Top K",
                min_value=1,
                max_value=max(10, len(active_docs)),
                value=min(8, len(active_docs)),
                key=f"e2e_topk_{corpus_key}",
            )
            run_e2e = st.form_submit_button("Run query", type="primary", icon=":material/search:")

        if run_e2e or user_query:
            q_trace = trace_preprocessing(user_query, active_config)
            st.markdown("**Intermediate query preprocessing:**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Stage": "1. Raw Tokens", "Tokens": ", ".join(q_trace["raw_tokens"])},
                        {"Stage": "2. Lowercased", "Tokens": ", ".join(q_trace["after_lowercase"])},
                        {"Stage": f"3. Hyphen ({opt_hyphen})", "Tokens": ", ".join(q_trace["after_hyphen"])},
                        {"Stage": "4. Stop Words Removed", "Tokens": ", ".join(q_trace["after_stopwords"])},
                        {"Stage": f"5. Final ({opt_norm})", "Tokens": ", ".join(q_trace["final_tokens"])},
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

            if retrieval_mode == "TF-IDF Vector Space":
                hits = tfidf_search(user_query, active_index, docs_by_id, active_config, top_k=int(top_k_val))
                if hits:
                    st.success(f"Retrieved {len(hits)} ranked documents via TF-IDF Cosine Similarity.")
                    st.dataframe(pd.DataFrame(hits), width="stretch", hide_index=True)
                else:
                    st.warning("No matching documents found for the current query and preprocessing settings.")

            elif retrieval_mode == "Boolean AND (Inverted Index)":
                q_toks = q_trace["final_tokens"]
                posting_sets = [set(active_index.postings.get(t, ())) for t in q_toks]
                matched_ids = sorted(set.intersection(*posting_sets)) if posting_sets else []
                st.info(f"Boolean AND across {q_toks} matched {len(matched_ids)} document(s).")
                if matched_ids:
                    rows = [
                        {
                            "Doc ID": d_id,
                            "Filename": docs_by_id[d_id].filename,
                            "Type": docs_by_id[d_id].file_type,
                            "Title": docs_by_id[d_id].title,
                        }
                        for d_id in matched_ids[: int(top_k_val)]
                    ]
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            elif retrieval_mode in {"Positional Exact Phrase", "Biword Phrase"}:
                bw_idx, pos_idx = _cached_phrase_indexes(
                    active_docs, corpus_key, opt_lowercase, opt_stopwords, opt_hyphen, opt_norm
                )
                q_toks = q_trace["final_tokens"]
                if retrieval_mode == "Positional Exact Phrase":
                    res = pos_idx.search_phrase(q_toks)
                    st.info(f"Positional Index matched {len(res['doc_ids'])} document(s) in {res['time_us']} µs.")
                else:
                    res = bw_idx.search_phrase(q_toks)
                    st.info(f"Biword Index matched {len(res['doc_ids'])} document(s) in {res['time_us']} µs.")
                if res["doc_ids"]:
                    rows = [
                        {
                            "Doc ID": d_id,
                            "Filename": docs_by_id[d_id].filename,
                            "Type": docs_by_id[d_id].file_type,
                            "Title": docs_by_id[d_id].title,
                        }
                        for d_id in res["doc_ids"][: int(top_k_val)]
                    ]
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            else:  # Tolerant Spelling + Retrieval
                tol_eng = _cached_tolerant_engine(
                    active_docs, corpus_key, opt_lowercase, opt_stopwords, opt_hyphen, 2
                )
                sp_res = tol_eng.resolve_spelling(user_query, max_dist=2)
                st.info(
                    f"Corrected query: `{sp_res['corrected_query']}` "
                    f"(mode: {sp_res['match_mode']}, {len(sp_res['doc_ids'])} doc(s), {sp_res['time_us']} µs)"
                )
                if sp_res["doc_ids"]:
                    rows = [
                        {
                            "Doc ID": d_id,
                            "Filename": docs_by_id[d_id].filename,
                            "Type": docs_by_id[d_id].file_type,
                            "Title": docs_by_id[d_id].title,
                        }
                        for d_id in sp_res["doc_ids"][: int(top_k_val)]
                    ]
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ===========================================================================
# TAB 2: Text Preprocessing & Stemming vs Lemmatization (Task B)
# ===========================================================================
with tab_preproc:
    st.subheader("Step-by-step text preprocessing pipeline", anchor=False)

    p_col1, p_col2 = st.columns([1, 1], gap="medium")
    with p_col1:
        sample_source = st.segmented_control(
            "Input source",
            options=["Corpus document", "Custom text"],
            default="Corpus document",
            key="prep_source_mode",
        )
        if sample_source == "Corpus document":
            doc_opts = {f"Doc {d.doc_id}: {d.filename}": d.doc_id for d in active_docs}
            sel_doc_label = st.selectbox("Select document", list(doc_opts.keys()), key="prep_doc_select")
            sample_text = docs_by_id[doc_opts[sel_doc_label]].text
        else:
            sample_text = st.text_area(
                "Enter sample text to inspect preprocessing",
                value=(
                    "State-of-the-art university libraries are indexing real-time matrices "
                    "and better retrieval algorithms for full-text queries."
                ),
                height=120,
                key="prep_custom_text",
            )

        trace = trace_preprocessing(sample_text, active_config)
        stage_summary = pd.DataFrame(
            [
                {
                    "Pipeline Stage": "1. Tokenization (raw)",
                    "Token Count": len(trace["raw_tokens"]),
                    "Unique Terms": len(set(trace["raw_tokens"])),
                    "Sample Tokens (first 25)": ", ".join(trace["raw_tokens"][:25]),
                },
                {
                    "Pipeline Stage": f"2. Lowercasing ({'ON' if opt_lowercase else 'OFF'})",
                    "Token Count": len(trace["after_lowercase"]),
                    "Unique Terms": len(set(trace["after_lowercase"])),
                    "Sample Tokens (first 25)": ", ".join(trace["after_lowercase"][:25]),
                },
                {
                    "Pipeline Stage": f"3. Hyphen Handling ({opt_hyphen})",
                    "Token Count": len(trace["after_hyphen"]),
                    "Unique Terms": len(set(trace["after_hyphen"])),
                    "Sample Tokens (first 25)": ", ".join(trace["after_hyphen"][:25]),
                },
                {
                    "Pipeline Stage": f"4. Stop Word Removal ({'ON' if opt_stopwords else 'OFF'})",
                    "Token Count": len(trace["after_stopwords"]),
                    "Unique Terms": len(set(trace["after_stopwords"])),
                    "Sample Tokens (first 25)": ", ".join(trace["after_stopwords"][:25]),
                },
                {
                    "Pipeline Stage": f"5. Stem/Lemma ({opt_norm})",
                    "Token Count": len(trace["final_tokens"]),
                    "Unique Terms": len(set(trace["final_tokens"])),
                    "Sample Tokens (first 25)": ", ".join(trace["final_tokens"][:25]),
                },
            ]
        )
        st.dataframe(stage_summary, width="stretch", hide_index=True)

    with p_col2:
        with st.container(border=True):
            st.markdown("**Inverted index representation (corpus-wide)**")
            m1, m2, m3 = st.columns(3)
            m1.metric("Vocabulary size", active_index.vocab_size)
            m2.metric("Total postings", active_index.total_postings)
            m3.metric("Build time", f"{active_index.build_time_ms:.2f} ms")

            inv_filter = st.text_input(
                "Search inverted index term",
                placeholder="e.g., algorithm, index, tree...",
                key="inv_term_filter",
            )
            inv_rows = [
                {
                    "Term": term,
                    "Doc Freq": len(doc_ids),
                    "Total Corpus TF": sum(active_index.term_freqs[term].values()),
                    "Postings List (Doc IDs)": str(doc_ids),
                }
                for term, doc_ids in active_index.postings.items()
                if not inv_filter.strip() or inv_filter.lower() in term
            ]
            st.dataframe(pd.DataFrame(inv_rows[:200]), width="stretch", height=250, hide_index=True)

    st.divider()
    st.subheader("Stemming vs Lemmatization retrieval quality comparison", anchor=False)

    custom_eval_raw = st.text_input(
        "Optional custom benchmark queries (comma-separated; leave blank to use built-in 12-query suite)",
        value="",
        key="stem_lemma_custom_queries",
    )
    custom_q_tuple = tuple(q.strip() for q in custom_eval_raw.split(",") if q.strip())
    comp = _cached_stem_vs_lemma(active_docs, corpus_key, custom_q_tuple)

    summary_df = pd.DataFrame(comp["summary"])
    st.dataframe(summary_df, width="stretch", hide_index=True)

    c_left, c_right = st.columns([3, 2], gap="medium")
    with c_left:
        with st.container(border=True):
            st.markdown("**Retrieval quality metrics comparison (Top-5 evaluation)**")
            melted = summary_df.melt(
                id_vars=["Technique"],
                value_vars=["Avg Precision@5", "Avg Recall@5", "Avg F1@5", "Avg Top-K Cosine Sim"],
                var_name="Metric",
                value_name="Score",
            )
            q_chart = (
                alt.Chart(melted)
                .mark_bar()
                .encode(
                    x=alt.X("Metric:N", title="Evaluation metric"),
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                    color="Technique:N",
                    xOffset="Technique:N",
                    tooltip=["Technique", "Metric", "Score"],
                )
                .properties(height=280)
            )
            st.altair_chart(q_chart, width="stretch")

    with c_right:
        with st.container(border=True):
            st.markdown("**Surface word conflation & over-stemming audit**")
            col_a, col_b = st.columns(2)
            col_a.metric("Porter over-stemming conflicts", comp["stem_collisions"])
            col_b.metric("Lemmatization conflicts", comp["lemma_collisions"])
            if comp["collision_examples"]:
                st.caption("Observed false conflations in Porter Stemmer: " + "; ".join(comp["collision_examples"]))
            st.dataframe(pd.DataFrame(comp["word_examples"]), width="stretch", height=205, hide_index=True)

    with st.expander("Per-query evaluation breakdown", expanded=False):
        st.dataframe(pd.DataFrame(comp["per_query"]), width="stretch", hide_index=True)

    collision_note = (
        f"observed false conflations such as {'; '.join(comp['collision_examples'][:3])}"
        if comp["collision_examples"]
        else "aggressive suffix stripping across distinct roots"
    )
    st.success(
        f"**Conclusion ({comp['eval_query_count']} benchmark queries):** **{comp['winner']}** is more suitable "
        f"for this dataset. Porter Stemming achieves stronger vocabulary compression "
        f"({summary_df.loc[summary_df['Technique']=='Porter Stemming', 'Vocab Reduction (%)'].iloc[0]}% vs "
        f"{summary_df.loc[summary_df['Technique']=='Lemmatization', 'Vocab Reduction (%)'].iloc[0]}%), "
        f"while causing {comp['stem_collisions']} over-stemming conflict(s) ({collision_note}). "
        f"Lemmatization preserves semantic distinctions, resolves irregular forms, and achieves "
        f"Avg Precision@5 = {summary_df.loc[summary_df['Technique']=='Lemmatization', 'Avg Precision@5'].iloc[0]} "
        f"and Avg F1@5 = {summary_df.loc[summary_df['Technique']=='Lemmatization', 'Avg F1@5'].iloc[0]}."
    )


# ===========================================================================
# TAB 3: Phrase Query Processing: Biword vs Positional Index (Task C)
# ===========================================================================
with tab_phrase:
    st.subheader("Biword Index vs Positional Index representation", anchor=False)
    bw_idx, pos_idx = _cached_phrase_indexes(
        active_docs, corpus_key, opt_lowercase, opt_stopwords, opt_hyphen, opt_norm
    )

    rep1, rep2 = st.columns(2, gap="medium")
    with rep1:
        with st.container(border=True):
            st.markdown("**Biword index representation (`\"w1 w2\" -> [doc_ids]`)**")
            b1, b2 = st.columns(2)
            b1.metric("Unique biwords", bw_idx.num_biwords)
            b2.metric("Build time", f"{bw_idx.build_time_ms:.2f} ms")
            bw_filter = st.text_input("Filter biwords", placeholder="e.g., machine learning", key="bw_filter")
            bw_rows = [
                {"Biword": bw, "Doc Freq": len(dids), "Postings": str(dids)}
                for bw, dids in bw_idx.postings.items()
                if not bw_filter.strip() or bw_filter.lower() in bw
            ]
            st.dataframe(pd.DataFrame(bw_rows[:150]), width="stretch", height=220, hide_index=True)

    with rep2:
        with st.container(border=True):
            st.markdown("**Positional index representation (`term -> {doc_id: [positions]}`)**")
            p1, p2 = st.columns(2)
            p1.metric("Unique terms", pos_idx.vocab_size)
            p2.metric("Total positions stored", pos_idx.total_positions)
            pos_filter = st.text_input("Filter positional terms", placeholder="e.g., retrieval", key="pos_filter")
            pos_rows = [
                {
                    "Term": term,
                    "Doc Freq": len(d_map),
                    "Postings {doc_id: [pos]}": str(dict(list(d_map.items())[:5]))
                    + (" ..." if len(d_map) > 5 else ""),
                }
                for term, d_map in pos_idx.postings.items()
                if not pos_filter.strip() or pos_filter.lower() in term
            ]
            st.dataframe(pd.DataFrame(pos_rows[:150]), width="stretch", height=220, hide_index=True)

    st.divider()
    st.subheader("Interactive phrase & proximity query comparison", anchor=False)

    preset_phrases = suggest_sample_phrases(docs_by_id, bw_idx, pos_idx, active_config, limit=5)
    selected_preset = st.pills(
        "Quick test phrases from active dataset (prioritizes Biword false positives if present)",
        options=preset_phrases,
        default=preset_phrases[0],
        key=f"phrase_preset_pills_{corpus_key}",
    )
    phrase_input = st.text_input(
        "Enter phrase query (2 or more words)",
        value=selected_preset or preset_phrases[0],
        key=f"phrase_query_input_{corpus_key}_{selected_preset}",
    )
    phrase_tokens = preprocess_text(phrase_input, active_config)

    bw_res = bw_idx.search_phrase(phrase_tokens)
    pos_res = pos_idx.search_phrase(phrase_tokens)
    fp_ids = sorted(set(bw_res["doc_ids"]) - set(pos_res["doc_ids"]))

    res_c1, res_c2 = st.columns(2, gap="medium")
    with res_c1:
        with st.container(border=True):
            st.markdown("**Biword index query result**")
            st.caption(f"Biwords intersected: `{' AND '.join(bw_res['biwords_used'])}` | Time: `{bw_res['time_us']} µs`")
            st.metric("Documents returned (Biword)", len(bw_res["doc_ids"]))
            if bw_res["doc_ids"]:
                bw_table = [
                    {
                        "Doc ID": d_id,
                        "Filename": docs_by_id[d_id].filename,
                        "Status": "FALSE POSITIVE" if d_id in fp_ids else "True Match",
                    }
                    for d_id in bw_res["doc_ids"]
                ]
                st.dataframe(pd.DataFrame(bw_table), width="stretch", hide_index=True)
            else:
                st.info("No documents matched by Biword Index.")

    with res_c2:
        with st.container(border=True):
            st.markdown("**Positional index query result**")
            st.caption(f"Exact adjacent offset check (`pos_i + 1`) | Time: `{pos_res['time_us']} µs`")
            st.metric("Documents returned (Positional)", len(pos_res["doc_ids"]))
            if pos_res["doc_ids"]:
                pos_table = []
                for d_id in pos_res["doc_ids"]:
                    positions = pos_res["match_positions"].get(d_id, [])
                    snippet = extract_token_context(pos_idx.doc_tokens[d_id], positions[0]) if positions else ""
                    pos_table.append(
                        {
                            "Doc ID": d_id,
                            "Filename": docs_by_id[d_id].filename,
                            "Start Positions": str(positions),
                            "Context Snippet": snippet,
                        }
                    )
                st.dataframe(pd.DataFrame(pos_table), width="stretch", hide_index=True)
            else:
                st.info("No documents matched by Positional Index.")

    if fp_ids:
        st.warning(
            f"**False Positive Alert for `\"{phrase_input}\"`:** Biword Index returned {len(fp_ids)} false positive "
            f"document(s): {', '.join(f'Doc {d} ({docs_by_id[d].filename})' for d in fp_ids)}. "
            "Each individual biword exists somewhere in those documents, but the words never appear consecutively together."
        )

    with st.expander("Proximity query (Positional Index only: term1 NEAR/k term2)", expanded=False):
        px1, px2, px3 = st.columns(3)
        default_prox_parts = (preset_phrases[0].split() + ["retrieval", "index"])[:2]
        prox_t1 = px1.text_input("First term", value=default_prox_parts[0], key=f"prox_t1_{corpus_key}")
        prox_t2 = px2.text_input("Second term", value=default_prox_parts[1], key=f"prox_t2_{corpus_key}")
        prox_k = px3.slider("Max word distance (k)", min_value=1, max_value=15, value=5, key="prox_k")
        nt1 = preprocess_text(prox_t1, active_config)
        nt2 = preprocess_text(prox_t2, active_config)
        if nt1 and nt2:
            prox_res = pos_idx.search_proximity(nt1[0], nt2[0], prox_k)
            st.caption(f"Matched {len(prox_res['doc_ids'])} document(s) within {prox_k} tokens ({prox_res['time_us']} µs).")
            if prox_res["doc_ids"]:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Doc ID": d,
                                "Filename": docs_by_id[d].filename,
                                "Matching (pos1, pos2) pairs": str(prox_res["pairs"][d][:6]),
                            }
                            for d in prox_res["doc_ids"]
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )

    st.divider()
    st.subheader("Cases where Biword Index gives false positives & accuracy comparison", anchor=False)
    fp_findings = find_biword_false_positives(docs_by_id, bw_idx, pos_idx, active_config)
    if fp_findings:
        display_fps = [
            {k: v for k, v in row.items() if k != "False Positive IDs"}
            for row in fp_findings
        ]
        st.dataframe(pd.DataFrame(display_fps), width="stretch", hide_index=True)
    else:
        st.info("No false positives detected among default 3-word phrases under current preprocessing settings.")

    st.info(
        "**Why Positional Index gives more accurate phrase query results:**\n"
        "1. A **Biword Index** only checks pairwise adjacency; for a phrase $w_1\\ w_2\\ w_3$, it intersects "
        "`postings(\"w1 w2\")` and `postings(\"w2 w3\")`. Any document containing `\"w1 w2\"` in paragraph 1 and "
        "`\"w2 w3\"` in paragraph 3 becomes a **false positive**.\n"
        "2. A **Positional Index** stores exact integer word offsets per document and verifies $p_2 = p_1 + 1, p_3 = p_2 + 1, \\dots$, "
        "yielding **100% precision (zero false positives)** for phrases of any length, plus support for `NEAR/k` proximity queries."
    )


# ===========================================================================
# TAB 4: Dictionary Search using BST and B-Tree (Task D)
# ===========================================================================
with tab_trees:
    st.subheader("Dictionary search: Binary Search Tree vs B-Tree", anchor=False)

    t_c1, t_c2, t_c3 = st.columns(3)
    btree_t = t_c1.slider("B-Tree minimum degree (t)", min_value=2, max_value=16, value=4, key="btree_t")
    insertion_order = t_c2.selectbox(
        "Dictionary insertion order",
        options=["corpus", "shuffled", "sorted"],
        index=0,
        key="tree_insert_order",
        help="'corpus': order terms appear in documents; 'shuffled': random order; 'sorted': alphabetical (shows skewed BST worst case).",
    )
    repeats = t_c3.slider("Timing iterations per query", min_value=100, max_value=2000, value=500, step=100, key="tree_repeats")

    tree_bundle = build_dictionary_trees(active_index, btree_t=btree_t, insertion_order=insertion_order)
    bst = tree_bundle["bst"]
    btree = tree_bundle["btree"]
    bst_st = tree_bundle["bst_stats"]
    bt_st = tree_bundle["btree_stats"]

    m_col1, m_col2 = st.columns(2, gap="medium")
    with m_col1:
        with st.container(border=True):
            st.markdown("**Binary Search Tree (BST) structure**")
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Terms", bst_st["size"])
            s2.metric("Height", bst_st["height"])
            s3.metric("Avg depth", bst_st["avg_depth"])
            s4.metric("Build (ms)", tree_bundle["bst_build_ms"])

    with m_col2:
        with st.container(border=True):
            st.markdown(f"**B-Tree (t = {btree_t}, max {bt_st['max_keys_per_node']} keys/node)**")
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Terms", bt_st["size"])
            b2.metric("Height", bt_st["height"])
            b3.metric("Nodes", bt_st["node_count"])
            b4.metric("Build (ms)", tree_bundle["btree_build_ms"])

    default_bench_queries = "\n".join(_default_tree_queries(active_index))
    bench_text = st.text_area(
        "Experimental queries (one query per line)",
        value=default_bench_queries,
        height=150,
        key=f"tree_bench_queries_{corpus_key}",
    )
    raw_queries = [q.strip() for q in bench_text.splitlines() if q.strip()]
    normalized_queries = [
        (q, preprocess_text(q, active_config) or q.lower().split())
        for q in raw_queries
    ]

    bench_res = benchmark_tree_queries(bst, btree, normalized_queries, repeats=repeats)
    rows_clean = [{k: v for k, v in r.items() if k != "matched_doc_ids"} for r in bench_res["rows"]]
    bench_df = pd.DataFrame(rows_clean)

    st.markdown("**Experimental results table (averaged over repeated lookups):**")
    st.dataframe(bench_df, width="stretch", hide_index=True)

    summary = bench_res["summary"]
    k_a, k_b, k_c, k_d = st.columns(4)
    k_a.metric("Avg BST Search (µs)", summary["avg_bst_search_us"])
    k_b.metric("Avg B-Tree Search (µs)", summary["avg_btree_search_us"])
    k_c.metric("Avg BST Retrieval (µs)", summary["avg_bst_retrieval_us"])
    k_d.metric("Avg B-Tree Retrieval (µs)", summary["avg_btree_retrieval_us"])

    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        with st.container(border=True):
            st.markdown("**Query search time & retrieval time (µs)**")
            t_melt = bench_df.melt(
                id_vars=["Query"],
                value_vars=["BST Search (µs)", "B-Tree Search (µs)", "BST Retrieval (µs)", "B-Tree Retrieval (µs)"],
                var_name="Metric",
                value_name="Time (µs)",
            )
            time_chart = (
                alt.Chart(t_melt)
                .mark_bar()
                .encode(
                    x=alt.X("Query:N", sort=None),
                    y=alt.Y("Time (µs):Q"),
                    color="Metric:N",
                    xOffset="Metric:N",
                    tooltip=["Query", "Metric", "Time (µs)"],
                )
                .properties(height=280)
            )
            st.altair_chart(time_chart, width="stretch")

    with ch2:
        with st.container(border=True):
            st.markdown("**Tree nodes visited per query**")
            n_melt = bench_df.melt(
                id_vars=["Query"],
                value_vars=["BST Nodes Visited", "B-Tree Nodes Visited"],
                var_name="Structure",
                value_name="Nodes Visited",
            )
            node_chart = (
                alt.Chart(n_melt)
                .mark_bar()
                .encode(
                    x=alt.X("Query:N", sort=None),
                    y=alt.Y("Nodes Visited:Q"),
                    color="Structure:N",
                    xOffset="Structure:N",
                    tooltip=["Query", "Structure", "Nodes Visited"],
                )
                .properties(height=280)
            )
            st.altair_chart(node_chart, width="stretch")

    st.info(
        f"**Tree Performance Inference (Insertion Order: `{insertion_order}`):**\n"
        f"- **Tree Height & Node Visits:** B-Tree maintains a strictly balanced height of **{bt_st['height']}** "
        f"(averaging **{summary['avg_btree_nodes']}** node visits/query), compared to BST height **{bst_st['height']}** "
        f"(averaging **{summary['avg_bst_nodes']}** node visits/query). In disk/page-based IR dictionaries, B-Tree minimizes I/O hops.\n"
        f"- **Wall-Clock Latency:** Average lookup winner is **{summary['search_winner']}** "
        f"(BST `{summary['avg_bst_search_us']} µs` vs B-Tree `{summary['avg_btree_search_us']} µs`). "
        "Under random/corpus insertion in pure RAM, a BST's single pointer comparison per hop can be slightly faster "
        "than B-Tree's intra-node binary search loop; however, switch insertion order to **`sorted`** above to see "
        "an unbalanced BST degrade to linear $O(V)$ height while B-Tree stays rock-steady at logarithmic height!"
    )


# ===========================================================================
# TAB 5: Tolerant Retrieval (Task E)
# ===========================================================================
with tab_tolerant:
    st.subheader("Tolerant retrieval for imperfect queries", anchor=False)
    kgram_size = st.segmented_control("K-gram size (k)", options=[2, 3], default=2, key="tol_k_val")
    tol_engine = _cached_tolerant_engine(
        active_docs, corpus_key, opt_lowercase, opt_stopwords, opt_hyphen, int(kgram_size or 2)
    )

    t_sub1, t_sub2, t_sub3, t_sub4 = st.tabs(
        [
            "Wildcard & K-Gram Index",
            "Edit Distance & Spelling Correction",
            "Phonetic Correction (Soundex)",
            "All Imperfect Query Experiments",
        ]
    )

    tol_defaults = build_tolerant_queries(tol_engine)
    default_wc = tol_defaults[0][0]
    default_sp = tol_defaults[5][0]
    default_ed_typo = tol_defaults[4][0]
    default_ed_target = tol_engine.resolve_edit_distance(default_ed_typo, max_dist=3)["best_term"] or "retrieval"
    default_ph = tol_defaults[6][0]

    with t_sub1:
        wc1, wc2 = st.columns([2, 1])
        wildcard_q = wc1.text_input(
            "Enter wildcard query (* matches zero or more chars)",
            value=default_wc,
            key=f"wildcard_input_{corpus_key}",
        )
        wc_method = wc2.segmented_control(
            "Index method",
            options=["kgram", "permuterm"],
            default="kgram",
            key="wc_method",
        )
        wc_res = tol_engine.resolve_wildcard(wildcard_q, method=wc_method or "kgram")
        st.caption(
            f"Matched **{len(wc_res['matched_terms'])}** dictionary terms across **{len(wc_res['doc_ids'])}** documents "
            f"in `{wc_res['time_us']} µs`."
        )
        if wc_res["kgrams_used"]:
            st.write("**K-grams intersected:**", ", ".join(f"`{g}`" for g in wc_res["kgrams_used"]))
        st.write("**Expanded vocabulary terms:**", ", ".join(f"`{t}`" for t in wc_res["matched_terms"][:30]) or "None")
        if wc_res["doc_ids"]:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Doc ID": d_id,
                            "Filename": docs_by_id[d_id].filename,
                            "Title": docs_by_id[d_id].title,
                        }
                        for d_id in wc_res["doc_ids"]
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

    with t_sub2:
        sp_c1, sp_c2 = st.columns(2, gap="medium")
        with sp_c1:
            with st.container(border=True):
                st.markdown("**Multi-word spelling correction (K-Gram + Edit Distance)**")
                noisy_q = st.text_input(
                    "Enter misspelled query",
                    value=default_sp,
                    key=f"spelling_input_{corpus_key}",
                )
                max_ed = st.slider("Max Levenshtein distance", 1, 3, 2, key="max_ed_slider")
                sp_res = tol_engine.resolve_spelling(noisy_q, max_dist=max_ed)
                st.success(
                    f"Corrected query: **`{sp_res['corrected_query']}`** "
                    f"({len(sp_res['doc_ids'])} doc(s) via {sp_res['match_mode']}, {sp_res['time_us']} µs)"
                )
                st.dataframe(pd.DataFrame(sp_res["word_corrections"]), width="stretch", hide_index=True)

        with sp_c2:
            with st.container(border=True):
                st.markdown("**Levenshtein Edit Distance DP matrix inspector**")
                ed1, ed2 = st.columns(2)
                w_a = ed1.text_input("Misspelled word", value=default_ed_typo, key=f"ed_word_a_{corpus_key}")
                w_b = ed2.text_input("Target word", value=default_ed_target, key=f"ed_word_b_{corpus_key}")
                dist_val = levenshtein_distance(w_a.lower(), w_b.lower())
                st.metric("Edit distance", dist_val)
                dp = levenshtein_matrix(w_a.lower(), w_b.lower())
                col_labels = ["0:ε"] + [f"{j}:{ch}" for j, ch in enumerate(w_b.lower(), start=1)]
                row_labels = ["0:ε"] + [f"{i}:{ch}" for i, ch in enumerate(w_a.lower(), start=1)]
                dp_df = pd.DataFrame(dp, index=row_labels, columns=col_labels)
                st.dataframe(dp_df, width="stretch")

    with t_sub3:
        ph_q = st.text_input(
            "Enter phonetically misspelled query word",
            value=default_ph,
            key=f"soundex_input_{corpus_key}",
        )
        ph_res = tol_engine.resolve_phonetic(ph_q)
        p_m1, p_m2, p_m3 = st.columns(3)
        p_m1.metric("Soundex code", ph_res["soundex_code"])
        p_m2.metric("Phonetic matches", len(ph_res["matched_terms"]))
        p_m3.metric("Docs retrieved", len(ph_res["doc_ids"]))
        st.write("**Matching vocabulary terms:**", ", ".join(f"`{t}` (`{soundex_code(t)}`)" for t in ph_res["matched_terms"]) or "None")
        if ph_res["doc_ids"]:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Doc ID": d_id,
                            "Filename": docs_by_id[d_id].filename,
                            "Title": docs_by_id[d_id].title,
                        }
                        for d_id in ph_res["doc_ids"]
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

    with t_sub4:
        st.markdown("**Experimental evaluation across all 5 tolerant retrieval methods:**")
        tol_rows = run_tolerant_experiments(tol_engine)
        st.dataframe(pd.DataFrame(tol_rows), width="stretch", hide_index=True)


# ===========================================================================
# TAB 6: Compulsory Inference & Discussion (Task G)
# ===========================================================================
with tab_inference:
    st.subheader("Compulsory Inference and Discussion", anchor=False)
    comp_data = _cached_stem_vs_lemma(active_docs, corpus_key, ())
    bw_i, pos_i = _cached_phrase_indexes(
        active_docs, corpus_key, opt_lowercase, opt_stopwords, opt_hyphen, opt_norm
    )
    fp_list = find_biword_false_positives(docs_by_id, bw_i, pos_i, active_config)
    trees_inf = build_dictionary_trees(active_index, btree_t=4, insertion_order="corpus")
    inf_queries = [
        (q, preprocess_text(q, active_config) or q.lower().split())
        for q in _default_tree_queries(active_index)[:5]
    ]
    bench_inf = benchmark_tree_queries(
        trees_inf["bst"],
        trees_inf["btree"],
        inf_queries,
        repeats=300,
    )
    tol_inf = run_tolerant_experiments(
        _cached_tolerant_engine(active_docs, corpus_key, True, True, "split", 2)
    )

    stem_r = next(r for r in comp_data["summary"] if r["Technique"] == "Porter Stemming")
    lemma_r = next(r for r in comp_data["summary"] if r["Technique"] == "Lemmatization")
    base_r = next(r for r in comp_data["summary"] if r["Technique"] == "No Normalization (Baseline)")
    inf_collisions = (
        f" (e.g., {'; '.join(comp_data['collision_examples'][:3])})"
        if comp_data["collision_examples"]
        else ""
    )
    fp_examples_txt = (
        f" (such as {', '.join(repr(f['Phrase Query']) for f in fp_list[:3])})"
        if fp_list
        else ""
    )
    tol_sample_txt = ", ".join(f"`{r['Imperfect Query']}`" for r in tol_inf[:5])

    inference_markdown = f"""### 1. Which preprocessing technique improved retrieval quality?
- **Lowercasing, Hyphen Splitting, and Stop Word Removal** reduced index noise and ensured consistent matching across case and hyphenated variants, while **Lemmatization** yielded **F1@5 = {lemma_r['Avg F1@5']}** and **Recall@5 = {lemma_r['Avg Recall@5']}** compared to the un-normalized baseline (**F1@5 = {base_r['Avg F1@5']}, Recall@5 = {base_r['Avg Recall@5']}**).

### 2. Was stemming or lemmatization better for the selected dataset?
- **{comp_data['winner']}** was better suited for this {len(active_docs)}-document corpus ({dataset_source}).
- Porter Stemming reduced vocabulary to **{stem_r['Vocabulary Size']} terms ({stem_r['Vocab Reduction (%)']}% reduction)** vs Lemmatization (**{lemma_r['Vocabulary Size']} terms, {lemma_r['Vocab Reduction (%)']}% reduction**), while causing **{comp_data['stem_collisions']} over-stemming conflict(s)**{inf_collisions} and achieving Avg Precision@5 = **{stem_r['Avg Precision@5']}** vs **{lemma_r['Avg Precision@5']}** for Lemmatization.

### 3. Which phrase query index was more accurate?
- **Positional Index** was strictly more accurate (**100% phrase precision, 0 false positives**).
- On this corpus, the Biword Index produced **{len(fp_list)}** verified 3-word false-positive phrase query case(s){fp_examples_txt} where consecutive biwords occurred in separate places within the same document.

### 4. Which tree structure was faster?
- Under corpus-order insertion (`{trees_inf['bst_stats']['size']}` terms), **B-Tree (`t=4`)** maintained a compact balanced height of **{trees_inf['btree_stats']['height']}** (averaging **{bench_inf['summary']['avg_btree_nodes']}** node visits/query) vs BST height **{trees_inf['bst_stats']['height']}** (averaging **{bench_inf['summary']['avg_bst_nodes']}** node visits/query).
- In pure in-memory Python RAM (`repeats=300`), average lookup time was `{bench_inf['summary']['avg_bst_search_us']} µs` (BST) vs `{bench_inf['summary']['avg_btree_search_us']} µs` (B-Tree) — making **{bench_inf['summary']['search_winner']}** faster in raw in-memory pointer hops, whereas **B-Tree** requires fewer node/page accesses and completely prevents the $O(V)$ worst-case slowdown when terms arrive in sorted order.

### 5. How tolerant was the retrieval model?
- The tolerant retrieval module successfully resolved **{sum(1 for r in tol_inf if r['Docs Retrieved'] > 0)}/{len(tol_inf)}** imperfect queries ({tol_sample_txt}, etc.) spanning wildcards, edit-distance typos, and Soundex phonetic variants.

### 6. What are the limitations of the system?
1. **Lexical dependency**: TF-IDF, Boolean, and positional retrieval still rely on lexical overlap unless expanded with synonyms or dense neural embeddings.
2. **Dictionary-bound tolerant retrieval**: Spelling correction and Soundex cannot correct out-of-vocabulary domain acronyms or multi-character semantic paraphrases.
3. **In-memory indexes**: Indexes and B-Tree nodes reside in RAM without disk serialization or compressed variable-byte postings.
4. **Heuristic lemmatization**: Without full POS-tagging context, ambiguous words cannot be disambiguated by syntactic role.

### 7. How can the system be improved?
1. Add **Okapi BM25** scoring and **dense vector embeddings / hybrid reranking** for semantic synonym retrieval.
2. Persist compressed **VarByte / Elias-Gamma** postings and serialized B-Trees to disk for multi-gigabyte scalability.
3. Integrate **SymSpell** or **context-aware neural spellcheckers** to reduce edit-distance candidate scan overhead on large vocabularies.
4. Add **query-time snippet highlighting** and **relevance feedback (Rocchio)** to iteratively refine results.
"""

    st.markdown(inference_markdown)
    st.download_button(
        "Download live inference report (.md)",
        data=inference_markdown,
        file_name="IR_Inference_Discussion.md",
        mime="text/markdown",
        icon=":material/download:",
        key="download_inference_btn",
    )
