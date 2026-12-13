# End-to-End Information Retrieval System — Assignment 1 Report

**Course:** Information Retrieval (`AIMLCZG537 / DSECLZG537`, S1-26)  
**Programme:** BITS Pilani — WILP

---

## Team Members

| Reg No | Name | Contribution |
|---|---|---:|
| `2025DA04111` | CHODAGAM THANUJA | 100 |
| `2025DA04038` | ATMURI BHANU PRAKASH | 100 |
| `2025DA04089` | CHETHI AKSHITHA | 100 |
| `2025DA04243` | YASASWI KOLACHANA | 100 |
| `2025DA04148` | SADASIVUNI PRADEEP CHANDRA | 100 |

---

## 1. System Architecture (Streamlit end-to-end workflow)

The Information Retrieval system is implemented as a self-contained, single-file **Streamlit** web application (`app.py`) integrating pure-Python IR pipelines that execute all ingestion, preprocessing, indexing, retrieval, tree comparison, and tolerant retrieval tasks interactively without external NLP corpus downloads.

| Section in `app.py` | Responsibility |
|---|---|
| Document Ingestion & Preprocessing | Multi-format file upload parsing (`.txt`, `.pdf`, `.docx`, `.xlsx`, `.csv`, `.tsv`, `.md`, `.json`, `.html`, `.xml`, `.zip` with pure-Python `.xlsx`/`.pdf` fallbacks), tokenization, lowercasing, configurable hyphen handling (`split`, `join`, `keep`, `both`), stop-word removal, Porter Stemmer, Morphological Lemmatizer, Inverted Index, TF-IDF ranking, and Stemming vs Lemmatization evaluation. |
| Phrase Indexing | Biword Index, Positional Index, phrase intersection, `NEAR/k` proximity search, token context extraction, false-positive proof breakdown, and automatic Biword false-positive detection. |
| Dictionary Trees | Iterative Binary Search Tree (BST) and balanced B-Tree (configurable minimum degree `t`) dictionary implementations with nanosecond-precision search/retrieval timing benchmarks across corpus, shuffled, and sorted insertion orders. |
| Tolerant Retrieval | All 5 tolerant retrieval methods: Permuterm Wildcard Index, K-Gram Index (`k = 2, 3`), Levenshtein Edit Distance (with full DP matrix visualization), K-Gram + Edit Distance Spelling Correction, and Soundex Phonetic Retrieval. |
| Streamlit Front-End UI | Interactive 5-tab interface: (1) Dataset & End-to-End Search, (2) Preprocessing & Stem vs Lemma, (3) Phrase Queries (Biword vs Positional), (4) Dictionary Search (BST vs B-Tree), and (5) Tolerant Retrieval. |

---

## 2. Dataset Used

The benchmark document collection in `dataset/` contains **55 documents** across **5 file formats** covering Information Retrieval, Machine Learning, NLP, Database Indexing, and Systems topics (including dedicated documents designed to expose biword phrase false positives and stemming vs lemmatization edge cases):

| Format | Count | Representative Content |
|---|---:|---|
| `.txt` | 15 | Inverted index basics, Boolean & TF-IDF models, Porter stemming, lemmatization, biword/positional false positives, BST/B-Tree, tolerant retrieval |
| `.pdf` | 10 | Machine learning algorithms, neural IR, NLP, distributed search, PageRank, Zipf's law, evaluation metrics |
| `.docx` | 10 | Relational & NoSQL indexing, BM25, clustering, classification, index compression, web crawling, cybersecurity logs |
| `.xlsx` | 10 | IR algorithm benchmarks, stemming vs lemma cases, tree structure metrics, tolerant retrieval & biword matrices |
| `.csv` | 10 | Search engine components, tokenization edge cases, cloud storage tiers, IR papers, OS, networking, AI governance |
| **Total** | **55** | **Multi-format corpus ingested via Streamlit `st.file_uploader`** |

---

## B. Text Preprocessing & Stemming vs Lemmatization

The preprocessing pipeline supports configurable **tokenization**, **lowercasing**, **hyphen handling** (`split`, `join`, `keep`, `both`), **stop-word removal**, and **normalization** (`none`, `stem`, `lemmatize`, `both`). Evaluating 12 benchmark queries at Top-5 retrieval on the 55-document corpus yielded:

| Technique | Vocab | Vocab Red. | Build (ms) | Avg P@5 | Avg R@5 | Avg F1@5 | MRR | Avg Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No Normalization (Baseline) | 1,210 | 0.00% | 49.39 | 0.6292 | 0.6749 | 0.5702 | 1.0000 | 0.1977 |
| Porter Stemming | 952 | 21.32% | 92.16 | 0.5889 | 0.6977 | 0.5489 | 1.0000 | 0.2078 |
| **Lemmatization** | **1,035** | **14.46%** | **24.49** | **0.6194** | **0.7046** | **0.5726** | **1.0000** | **0.2019** |

| Word Variants | Porter Stem | Lemma | Observed Effect |
|---|---|---|---|
| `university` / `universe` / `universal` | `univers` | `university` / `universe` / `universal` | Porter over-stems distinct concepts (collision) |
| `organization` / `organic` | `organ` | `organization` / `organic` | Porter conflates business & chemistry terms |
| `indices` / `matrices` / `better` | `indic` / `matric` / `better` | `index` / `matrix` / `good` | Lemmatization resolves irregular forms |

---

## C. Phrase Query Processing: Biword vs Positional Index

Under default preprocessing (`lowercase=True`, stop words removed, `hyphen='split'`, `norm='lemmatize'`), the corpus produced **2,160 unique biwords** (**2,328 postings**) in the Biword Index and **1,035 unique terms** across **2,482 token positions** in the Positional Index. (With stop words retained and un-normalized tokens: 2,526 biwords and 1,247 terms / 2,874 positions.)

| Phrase Query | Biwords Checked | Biword | Positional | FP | Biword Prec. | Pos. Prec. | False Positive Document(s) |
|---|---|---:|---:|---:|---:|---:|---|
| `machine learning algorithms` | `"machine learn" AND "learn algorithm"` | 3 | 2 | **1** | 66.7% | 100.0% | `Doc 8 (doc_08_false_positive_biword_case1.txt)` |
| `information retrieval system` | `"information retrieval" AND "retrieval system"` | 5 | 4 | **1** | 80.0% | 100.0% | `Doc 9 (doc_09_false_positive_biword_case2.txt)` |
| `natural language processing` | `"natural language" AND "language process"` | 2 | 1 | **1** | 50.0% | 100.0% | `Doc 25 (doc_25_false_positive_nlp_case3.pdf)` |

Inside `Doc 8 (doc_08_false_positive_biword_case1.txt)`, `"machine learn"` appears at positions `[8, 33]` while `"learn algorithm"` appears at positions `[22, 35]` — never consecutively. The Positional Index checks consecutive offsets ($p_{i+1} = p_i + 1$), achieving **100% phrase precision (0 false positives)** and supporting `NEAR/k` queries.

---

## D. Dictionary Search Comparison: Binary Search Tree vs B-Tree

Both dictionary structures indexed all **1,035 lemmatized vocabulary terms** and were benchmarked over 10 queries (single-term, multi-term, rare, and out-of-vocabulary) averaged across 200 repeats:

| Insertion Order | BST Height | BST Avg Depth | B-Tree (`t=4`) Height | B-Tree Nodes | Avg BST Search (µs) | Avg B-Tree Search (µs) | Avg Nodes (BST vs B-Tree) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Corpus Order | 27 | 12.29 | 4 | 227 | 1.320 | 3.143 | 10.80 vs 5.00 |
| Sorted Alphabetical | 1,035 | 518.00 | 5 | 343 | 90.634 | 3.505 | 823.40 vs 6.80 |

| Query (Corpus Order, `t=4`) | Terms | Docs | BST Search (µs) | B-Tree Search (µs) | BST Retr. (µs) | B-Tree Retr. (µs) | BST Nodes | B-Tree Nodes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `index` | 1/1 | 26 | 0.561 | 1.623 | 1.788 | 2.598 | 3 | 2 |
| `retrieval` | 1/1 | 20 | 0.506 | 1.571 | 1.512 | 2.671 | 3 | 3 |
| `algorithm` | 1/1 | 9 | 1.097 | 2.751 | 2.119 | 3.753 | 9 | 4 |
| `information retrieval` | 2/2 | 9 | 0.985 | 4.088 | 5.678 | 9.014 | 7 | 7 |
| `machine learning` | 2/2 | 4 | 2.258 | 4.492 | 4.707 | 7.088 | 19 | 8 |
| `binary search tree` | 3/3 | 4 | 2.904 | 6.925 | 9.998 | 13.982 | 25 | 11 |
| `positional` | 1/1 | 6 | 1.407 | 1.893 | 2.386 | 2.922 | 12 | 3 |
| `soundex` | 1/1 | 2 | 1.144 | 2.720 | 2.158 | 3.621 | 10 | 4 |
| `levenshtein` | 1/1 | 2 | 1.143 | 2.593 | 2.139 | 3.571 | 10 | 4 |
| `quantumteleportation` | 0/1 | 0 | 1.197 | 2.776 | 2.010 | 3.549 | 10 | 4 |
| **Average** | — | — | **1.320** | **3.143** | **3.449** | **5.277** | **10.80** | **5.00** |

---

## E. Tolerant Retrieval Evaluation

All 5 tolerant retrieval strategies (Permuterm Index, K-Gram Index, Levenshtein Edit Distance, K-Gram + Edit Distance Spelling Correction, and Soundex Phonetic Correction) were evaluated on 9 imperfect queries:

| Imperfect Query | Method | Resolved / Corrected Term(s) | Docs | Latency (µs) |
|---|---|---|---:|---:|
| `retriev*` | Wildcard Prefix (K-Gram & Permuterm) | `retrieval, retrieve, retrieved` | 21 | 471.9 |
| `*indexing` | Wildcard Suffix (K-Gram & Permuterm) | `indexing` | 9 | 417.1 |
| `comp*ter` | Wildcard Infix (K-Gram & Permuterm) | `computer` | 1 | 518.7 |
| `algorthm` | K-Gram + Levenshtein Edit Distance | `algorithm` | 5 | 2,959.4 |
| `retreval` | K-Gram + Levenshtein Edit Distance | `retrieval` | 20 | 10,080.9 |
| `databse serch` | Multi-Word Spelling Correction | `database search` | 1 | 12,594.1 |
| `algorythmic` | Phonetic Correction (Soundex `A426`) | `algorithmic` (+ 4 phonetic matches) | 11 | 865.1 |
| `securitee` | Phonetic Correction (Soundex `S263`) | `security` | 2 | 159.6 |
| `retrievel` | Phonetic Correction (Soundex `R361`) | `retrieval` (+ 3 phonetic matches) | 22 | 519.6 |

---

## G. Inference and Discussion (Compulsory)

### 1. Which preprocessing technique improved retrieval quality?
**Lowercasing, hyphen splitting** (e.g., `real-time` -> `real`, `time`), and **stop-word removal** eliminated surface-form fragmentation and high-frequency noise. Adding **Lemmatization** on top of these steps produced the highest overall **Avg F1@5 (`0.5726`)** and **Avg Recall@5 (`0.7046`)** across the 12 benchmark queries, outperforming the un-normalized baseline (`Avg F1@5 = 0.5702`, `Avg Recall@5 = 0.6749`) and improving Avg Top-K Cosine Similarity from `0.1977` to `0.2019`.

### 2. Was stemming or lemmatization better for the selected dataset?
**Lemmatization** was better for this 55-document technical corpus. While Porter Stemming achieved greater vocabulary compression (**21.32%** reduction to 952 terms vs **14.46%** to 1,035 terms for Lemmatization), aggressive suffix stripping caused **3 over-stemming semantic collisions** (`university/universe/universal -> univers`; `organization/organic -> organ`), which lowered Avg Precision@5 from `0.6292` (baseline) to **`0.5889`** and Avg F1@5 to **`0.5489`**. Lemmatization recorded **0 collisions**, preserved domain distinctions, resolved irregular forms (`indices -> index`, `matrices -> matrix`), built faster (`24.49 ms` vs `92.16 ms`), and delivered the best F1@5 (**`0.5726`**) and Recall@5 (**`0.7046`**).

### 3. Which phrase query index was more accurate?
The **Positional Index** was strictly more accurate, achieving **100% phrase precision (0 false positives)**. In contrast, the Biword Index checks only whether adjacent 2-word pairs co-occur anywhere in a document and therefore generated false positives on 3+ word phrases such as `"machine learning algorithms"` (Doc 8), `"information retrieval system"` (Doc 9), and `"natural language processing"` (Doc 25). The Positional Index also supports arbitrary `NEAR/k` proximity queries, which Biword indexes cannot express.

### 4. Which tree structure was faster?
It depends on insertion order and memory vs disk hierarchy: in pure Python in-memory RAM under **corpus-order insertion**, the **BST** had lower raw wall-clock latency (**`1.320 µs`** vs **`3.143 µs`**) because a single key comparison per node avoids B-Tree's intra-node binary search loop. However, the **B-Tree (`t = 4`)** visited less than half as many nodes per query (**`5.00` vs `10.80`**), which directly minimizes disk page I/O. Moreover, under **sorted alphabetical insertion**, the unbalanced BST degenerated to height 1,035 (`823.4` nodes/query, **`90.634 µs`**), whereas B-Tree maintained height 5 (`6.8` nodes/query, **`3.505 µs`**) — making B-Tree **~25.9x faster** and asymptotically reliable.

### 5. How tolerant was the retrieval model?
The tolerant retrieval engine resolved **9/9 (100%)** imperfect test queries across all 5 techniques: prefix/suffix/infix wildcards (`retriev*`, `*indexing`, `comp*ter` via Permuterm and K-Gram), single- and multi-word typos (`algorthm`, `retreval`, `databse serch` via K-Gram filtering + Levenshtein edit distance <= 2), and phonetic misspellings (`algorythmic`, `securitee`, `retrievel` via Soundex), executing within ~160 µs to 12.6 ms.

### 6. What are the limitations of the system?
- **Lexical matching gap:** TF-IDF and inverted/positional indexes match surface or normalized tokens and cannot retrieve pure synonyms or conceptual paraphrases without semantic embeddings.
- **Vocabulary-bound correction:** Edit-distance and Soundex correction depend on terms already present in the indexed dictionary and fail on out-of-vocabulary acronyms or severe multi-character errors beyond the edit threshold.
- **In-memory architecture:** All postings lists, positional offsets, K-Gram maps, and B-Tree nodes are stored in RAM without disk serialization or postings compression.
- **Context-free lemmatization:** Rule-and-dictionary lemmatization operates on isolated tokens without sentence-level Part-of-Speech (POS) disambiguation.

### 7. How can the system be improved?
- **Semantic & probabilistic ranking:** Incorporate **Okapi BM25** scoring and dense neural embeddings (e.g., bi-encoder + cross-encoder reranking) for hybrid lexical-semantic retrieval.
- **Index compression & disk persistence:** Implement **Variable-Byte (VarByte)** or **Elias-Gamma** gap-encoded postings and page-aligned on-disk B-Trees.
- **Faster spelling correction:** Adopt **SymSpell** symmetric-delete indexing or BK-Trees to avoid linear Levenshtein candidate scans on large vocabularies.
- **Query & UI enhancements:** Add **Rocchio relevance feedback**, multi-field weighting (title vs body), and context-aware POS tagging.

---

## Virtual Lab Demo & Screenshot Evidence

Corresponding live screenshots / screen recordings captured during execution in the BITS Virtual Lab are stored in the `demo_evidence/` directory.

### 1. Dataset Upload
![Dataset Upload](image.png)

### 2. Document Collection
![Document Collection](image-1.png)

### 3. Interactive End-to-End Search
![Interactive End-to-End Search](<pic 3.png>)

### 4. Preprocessing Pipeline
![Preprocessing Pipeline](image-2.png)

### 5. Stemming vs Lemmatization
![Stemming vs Lemmatization](image-3.png)

### 6. Biword vs Positional Results
![Biword vs Positional Results](image-4.png)

### 7. Binary Search Tree vs B-Tree
![Binary Search Tree vs B-Tree](image-5.png)

### 8. Tolerant Retrieval
![Tolerant Retrieval](image-6.png)