# Information Retrieval — Assignment 1 Report

**Course:** Information Retrieval (`AIMLCZG537 / DSECLZG537`, S1-26)  
**Programme:** BITS Pilani — Work Integrated Learning Programmes (WILP) Division  
**Application Entry Point:** `app.py` (`streamlit run app.py`)

---

## 1. System Architecture & Virtual Lab Implementation

The system is implemented as a fully interactive, self-contained **Streamlit** application (`app.py`) backed by modular Python components:

| Module | Responsibility |
|---|---|
| `app.py` | Complete Streamlit UI across 6 tabs: Dataset & End-to-End Search, Preprocessing & Stem vs Lemma, Phrase Queries, Dictionary Trees (BST vs B-Tree), Tolerant Retrieval, and Compulsory Inference & Discussion. |
| `file_parsers.py` | Extracts text from `.txt`, `.pdf`, `.docx`, `.xlsx`, `.csv`, `.md`, `.json`, and `.zip` collections, with pure-Python standard-library fallbacks for `.xlsx` and `.pdf` so the system runs reliably in offline/restricted Virtual Lab environments. |
| `ir_preprocessing.py` | Implements raw tokenization, lowercasing, configurable hyphen handling (`split`, `join`, `keep`, `both`), stop word removal, pure-Python Porter Stemmer, dictionary-backed Morphological Lemmatizer, Inverted Index creation, TF-IDF vector space ranking, and Stemming vs Lemmatization evaluation. |
| `ir_indexes.py` | Implements Biword Index, Positional Index, proximity (`NEAR/k`) queries, context snippet extraction, and automatic Biword False Positive detection. |
| `ir_trees.py` | Implements iterative Binary Search Tree (BST) and balanced multi-way B-Tree (`t` configurable) with nanosecond-resolution timing benchmarks for query search time and full retrieval time. |
| `ir_tolerant.py` | Implements all 5 tolerant retrieval methods: Permuterm Wildcard Index, K-Gram Index, Levenshtein Edit Distance (+ DP matrix), K-Gram + Edit Distance Spelling Correction, and Soundex Phonetic Correction. |
| `dataset_generator.py` | Generates the 55-document multi-format benchmark corpus inside `dataset/`. |

### Executing on BITS Lab Portal (Virtual Lab)
1. Upload or clone the project folder into the Virtual Lab workspace.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit front end:
   ```bash
   streamlit run app.py --server.port 8501
   ```
4. Every preprocessing step, index representation, query evaluation, tree benchmark, tolerant retrieval demo, and inference summary executes directly inside the Streamlit browser UI without external scripts or static notebook outputs.

---

## 2. Dataset Summary (>= 50 Multi-Format Documents)

The bundled corpus (`dataset/`) contains **55 documents** across **5 file formats**:

| File Format | Count | Content Domain |
|---|---:|---|
| `.txt` | 15 | IR fundamentals, Porter stemming vs lemmatization, biword false positives, BST/B-Tree, tolerant retrieval |
| `.pdf` | 10 | Machine learning, neural IR, NLP, distributed search, PageRank, Zipf's law, evaluation metrics |
| `.docx` | 10 | Database indexing, BM25, clustering, classification, index compression, web crawling, cybersecurity |
| `.xlsx` | 10 | Structured benchmark matrices, morphology comparisons, tolerant retrieval cases, database matrices |
| `.csv` | 10 | Search components, tokenization edge cases, cloud storage tiers, OS, networking, AI governance |
| **Total** | **55** | **Multi-format corpus (all readable via `st.file_uploader` or bundled loader)** |

---

## 3. Task B — Text Preprocessing & Stemming vs Lemmatization

### Preprocessing Pipeline
All stages are inspectable live in the Streamlit UI (`Preprocessing & Stem vs Lemma` tab):
1. **Tokenization & Inverted Index Creation**: Regex word/compound extraction (`[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*`), mapping terms to sorted postings lists (`term -> [doc_ids]`) and per-document term frequencies.
2. **Lowercasing**: Folds case variants (`Information` -> `information`).
3. **Hyphen Handling**: Configurable across `split` (`real-time` -> `real`, `time`), `join` (`realtime`), `keep` (`real-time`), and `both`.
4. **Stop Word Removal**: Removes high-frequency English function words (`the`, `is`, `of`, `and`, etc.).
5. **Normalization**: Supports `Porter Stemming`, `Lemmatization`, `None`, or `Both`.

### Stemming vs Lemmatization Experimental Comparison (12 Benchmark Queries, Top-5 Evaluation)

| Technique | Vocabulary Size | Vocab Reduction (%) | Build Time (ms) | Avg Precision@5 | Avg Recall@5 | Avg F1@5 | MRR | Avg Top-K Cosine Sim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No Normalization (Baseline) | 1,210 | 0.00% | 4.87 | 0.6292 | 0.6749 | 0.5702 | 1.0000 | 0.1977 |
| Porter Stemming | 952 | 21.32% | 22.00 | 0.5889 | 0.6977 | 0.5489 | 1.0000 | 0.2078 |
| **Lemmatization** | **1,035** | **14.46%** | **7.10** | **0.6194** | **0.7046** | **0.5726** | **1.0000** | **0.2019** |

### Over-Stemming & Morphology Examples Observed

| Surface Word | Porter Stem | Lemma | Linguistic Impact |
|---|---|---|---|
| `university` / `universe` / `universal` | `univers` | `university` / `universe` / `universal` | Porter conflates distinct concepts (false match) |
| `organization` / `organic` | `organ` | `organization` / `organic` | Porter conflates business and chemistry terms |
| `policy` / `police` | `polici` / `polic` | `policy` / `police` | Lemmatization preserves domain meaning |
| `operating` / `opera` | `oper` / `opera` | `operate` / `opera` | Lemmatization separates OS operations from arts |
| `indices` / `matrices` / `better` | `indic` / `matric` / `better` | `index` / `matrix` / `good` | Lemmatization resolves irregular inflections |

**Conclusion & Justification:** **Lemmatization** is more suitable for this dataset. Although Porter Stemming achieves higher vocabulary compression (21.32% vs 14.46%), it introduces **4 over-stemming semantic collisions** (`university/universe -> univers`, `organization/organic -> organ`, etc.), degrading Avg Precision@5 from `0.6292` (baseline) to `0.5889`. Lemmatization achieves the highest overall **Avg F1@5 (`0.5726`)** and **Avg Recall@5 (`0.7046`)** with **0 false conflations**, faster build time (`7.10 ms` vs `22.00 ms`), and clean resolution of irregular plurals/adjectives.

---

## 4. Task C — Phrase Query Processing: Biword vs Positional Index

Under default lemmatized preprocessing:
- **Biword Index**: `2,160` unique biwords (`"w1 w2" -> [doc_ids]`)
- **Positional Index**: `1,044` unique terms storing `2,482` integer token positions (`term -> {doc_id: [pos1, pos2, ...]}`)

### Verified Biword False Positive Cases Detected in Corpus

| Phrase Query | Biwords Intersected | Biword Hits | Positional Hits | False Positives | False Positive Document |
|---|---|---:|---:|---:|---|
| `machine learning algorithms` | `"machine learn" AND "learn algorithm"` | 3 | 2 | **1** | `Doc 8 (doc_08_false_positive_biword_case1.txt)` |
| `information retrieval system` | `"information retrieval" AND "retrieval system"` | 5 | 4 | **1** | `Doc 9 (doc_09_false_positive_biword_case2.txt)` |
| `natural language processing` | `"natural language" AND "language process"` | 2 | 1 | **1** | `Doc 25 (doc_25_false_positive_nlp_case3.pdf)` |

**Why Positional Index is More Accurate:** A Biword Index evaluates 3+-word phrases by intersecting overlapping 2-word pairs. In `Doc 8`, `"machine learning"` appears in paragraph 1 and `"learning algorithms"` appears in paragraph 2—never `"machine learning algorithms"` consecutively—causing a false positive. The Positional Index checks exact adjacent offsets ($p_{i+1} = p_i + 1$), achieving **100% phrase precision (0 false positives)** and additionally supporting `NEAR/k` proximity queries.

---

## 5. Task D — Dictionary Search: Binary Search Tree vs B-Tree

Dictionary size: **1,035 terms**. Benchmarked across 10 diverse queries (single-term, multi-term, rare, and out-of-vocabulary) averaged over 500 repeats.

### Structural Comparison
- **Corpus-Order Insertion:** BST Height = `27` (Avg Depth = `12.29`) vs B-Tree (`t=4`) Height = **`4`** (`227` nodes).
- **Sorted Alphabetical Insertion:** BST degrades to Height = `1,035` (Avg Depth = `518.0`) vs B-Tree (`t=4`) Height = **`5`** (`343` nodes).

### 10-Query Experimental Results (Corpus Insertion Order, `t = 4`)

| Query | Terms Found | Docs Matched | BST Search (µs) | B-Tree Search (µs) | BST Retrieval (µs) | B-Tree Retrieval (µs) | BST Nodes | B-Tree Nodes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `index` | 1/1 | 26 | 0.284 | 0.843 | 0.817 | 1.428 | 3 | 2 |
| `retrieval` | 1/1 | 20 | 0.273 | 0.879 | 0.801 | 1.455 | 3 | 3 |
| `algorithm` | 1/1 | 9 | 0.611 | 1.402 | 1.170 | 2.113 | 9 | 4 |
| `information retrieval` | 2/2 | 9 | 0.598 | 2.393 | 3.814 | 4.840 | 7 | 7 |
| `machine learning` | 2/2 | 4 | 1.227 | 2.380 | 2.547 | 3.738 | 19 | 8 |
| `binary search tree` | 3/3 | 4 | 1.604 | 3.819 | 5.490 | 9.015 | 25 | 11 |
| `positional` | 1/1 | 6 | 0.787 | 1.048 | 1.344 | 1.626 | 12 | 3 |
| `soundex` | 1/1 | 2 | 0.646 | 1.448 | 1.192 | 2.022 | 10 | 4 |
| `levenshtein` | 1/1 | 2 | 0.643 | 1.404 | 1.208 | 1.986 | 10 | 4 |
| `quantumteleportation` | 0/1 | 0 | 0.683 | 1.464 | 1.128 | 1.917 | 10 | 4 |
| **Average** | — | — | **0.736** | **1.708** | **1.951** | **3.014** | **10.80** | **5.00** |

### Sorted Insertion Order Comparison (200 repeats)
- **Avg BST Search:** `52.811 µs` (`823.4` nodes/query) vs **Avg B-Tree Search:** **`2.138 µs`** (`6.8` nodes/query) -> **B-Tree is ~24.7x faster!**

**Inference:** B-Tree consistently visits fewer than half the nodes/pages (`5.0` vs `10.8` in corpus order; `6.8` vs `823.4` in sorted order). While a pure in-memory Python BST benefits from low per-node pointer-hop overhead when keys arrive in random/corpus order, any sorted or near-sorted insertion causes an unbalanced BST to collapse to $O(V)$ linear time, whereas B-Tree guarantees $O(t \log_t V)$ predictability and minimal disk-page I/O.

---

## 6. Task E — Tolerant Retrieval Experiments

All 5 tolerant retrieval methods were implemented and tested on 9 imperfect queries:

| Imperfect Query | Technique | Resolved / Corrected Term(s) | Docs Retrieved | Latency (µs) |
|---|---|---|---:|---:|
| `retriev*` | Wildcard Prefix (K-Gram & Permuterm) | `retrieval, retrieve, retrieved` | 21 | 122.3 |
| `*indexing` | Wildcard Suffix (K-Gram & Permuterm) | `indexing` | 9 | 97.7 |
| `comp*ter` | Wildcard Infix (K-Gram & Permuterm) | `computer` | 1 | 76.4 |
| `algorthm` | K-Gram + Levenshtein Edit Distance | `algorithm` | 5 | 608.5 |
| `retreval` | K-Gram + Levenshtein Edit Distance | `retrieval` | 20 | 1,607.3 |
| `databse serch` | Multi-Word Spelling Correction | `database search` | 1 | 1,581.3 |
| `algorythmic` | Phonetic Correction (Soundex `A426`) | `algorithmic` (+ 4 phonetic matches) | 11 | 142.2 |
| `securitee` | Phonetic Correction (Soundex `S263`) | `security` | 2 | 25.7 |
| `retrievel` | Phonetic Correction (Soundex `R361`) | `retrieval` (+ 3 phonetic matches) | 22 | 92.0 |

---

## 7. Task G — Compulsory Inference and Discussion

1. **Which preprocessing technique improved retrieval quality?**  
   Lowercasing, hyphen splitting (`state-of-the-art` -> `state`, `of`, `the`, `art`), and stop word removal eliminated surface noise and boosted recall. Adding **Lemmatization** yielded the highest overall **F1@5 (`0.5726`)** and **Recall@5 (`0.7046`)** over the un-normalized baseline (`F1@5 = 0.5702`, `Recall@5 = 0.6749`).

2. **Was stemming or lemmatization better for the selected dataset?**  
   **Lemmatization** was better. Porter Stemming compressed vocabulary more aggressively (`21.32%` vs `14.46%`), but caused 4 false conflation collisions (`university`/`universe`, `organization`/`organic`), dropping Avg Precision@5 to `0.5889` vs `0.6194` for Lemmatization.

3. **Which phrase query index was more accurate?**  
   **Positional Index** was strictly more accurate (`0` false positives), whereas the Biword Index produced 3 verified 3-word false-positive cases (`"machine learning algorithms"`, `"information retrieval system"`, `"natural language processing"`).

4. **Which tree structure was faster?**  
   In pure RAM under corpus-order insertion, BST had lower wall-clock latency (`0.736 µs` vs `1.708 µs`) due to simpler per-node Python comparisons, but **B-Tree** visited fewer than half as many nodes (`5.0` vs `10.8`) and was **~24.7x faster** (`2.138 µs` vs `52.811 µs`) under sorted dictionary insertion.

5. **How tolerant was the retrieval model?**  
   The model resolved **9/9 (100%)** tested imperfect queries—handling prefix/suffix/infix wildcards, single- and multi-word typos, and phonetic misspellings—within 25 µs to 1.6 ms.

6. **What are the limitations of the system?**  
   - Lexical retrieval (TF-IDF / Boolean / Positional) cannot match pure synonyms unless paired with dense semantic embeddings.
   - Tolerant correction is bounded by the indexed vocabulary and edit distance threshold ($d \le 2$ or $3$).
   - Indexes reside in memory without disk-backed compressed postings.
   - Morphological lemmatization operates on single tokens without full sentence POS disambiguation.

7. **How can the system be improved?**  
   - Add **Okapi BM25** and **hybrid neural dense retrieval / reranking**.
   - Implement **VarByte / Elias-Gamma** postings compression and disk-persisted B-Trees.
   - Adopt **SymSpell** symmetric delete indexing for constant-time spelling correction on million-term vocabularies.
   - Support **Rocchio relevance feedback** and multi-field weighted search (title vs body).

---

## 8. Demo & Virtual Lab Screenshot Checklist
When submitting on Taxila / BITS Portal, capture screenshots from the live Streamlit app (`streamlit run app.py`):
1. **Tab 1:** 55-document multi-format summary + End-to-End query preprocessing & TF-IDF results.
2. **Tab 2:** Preprocessing pipeline stages + Stemming vs Lemmatization comparison table & chart.
3. **Tab 3:** Biword vs Positional Index false positive alert for `"machine learning algorithms"`.
4. **Tab 4:** BST vs B-Tree 10-query benchmark table and latency/node-visit charts.
5. **Tab 5:** Tolerant Retrieval (Wildcard, Levenshtein DP matrix, Soundex, and 9-query summary).
6. **Tab 6:** Compulsory Inference & Discussion view.
