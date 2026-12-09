"""Generates a 55-document multi-format dataset (.txt, .pdf, .docx, .xlsx, .csv)
for Information Retrieval Assignment 1.

Each document contains authentic domain text covering Information Retrieval,
NLP, Machine Learning, Databases, Search Architecture, and Distributed Systems,
with controlled linguistic features for testing preprocessing, stemming vs
lemmatization, biword false positives, BST vs B-Tree lookup, and tolerant retrieval.
"""

from __future__ import annotations

import csv
import io
import textwrap
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import docx


def _write_simple_pdf(path: Path, title: str, body_paragraphs: list[str]) -> None:
    """Write a valid PDF 1.4 file with Helvetica text operators (no external deps)."""
    wrapped_lines: list[str] = [title, ""]
    for para in body_paragraphs:
        wrapped_lines.extend(textwrap.wrap(para, width=82))
        wrapped_lines.append("")

    # Split into pages (max ~42 lines per page)
    lines_per_page = 42
    pages_lines = [
        wrapped_lines[i : i + lines_per_page]
        for i in range(0, len(wrapped_lines), lines_per_page)
    ] or [[title]]

    def _pdf_escape(s: str) -> str:
        clean = s.encode("latin-1", errors="replace").decode("latin-1")
        return clean.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font (Helvetica)
    page_obj_nums: list[int] = []
    content_obj_nums: list[int] = []
    next_obj = 4
    for _ in pages_lines:
        page_obj_nums.append(next_obj)
        content_obj_nums.append(next_obj + 1)
        next_obj += 2

    kids_str = " ".join(f"{n} 0 R" for n in page_obj_nums)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [ {kids_str} ] /Count {len(page_obj_nums)} >>\nendobj\n".encode("ascii"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    for page_num, content_num, lines in zip(page_obj_nums, content_obj_nums, pages_lines):
        stream_cmds = ["BT", "/F1 11 Tf", "50 750 Td", "15 TL"]
        for idx, line in enumerate(lines):
            escaped = _pdf_escape(line)
            if idx == 0:
                stream_cmds.append(f"({escaped}) Tj")
            else:
                stream_cmds.append(f"T* ({escaped}) Tj")
        stream_cmds.append("ET")
        stream_bytes = ("\n".join(stream_cmds) + "\n").encode("latin-1")

        page_dict = (
            f"{page_num} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_num} 0 R >>\n"
            f"endobj\n"
        ).encode("ascii")
        content_obj = (
            f"{content_num} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"endstream\nendobj\n"
        )
        objects.append(page_dict)
        objects.append(content_obj)

    buffer = io.BytesIO()
    buffer.write(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(buffer.tell())
        buffer.write(obj)

    xref_pos = buffer.tell()
    buffer.write(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buffer.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buffer.write(f"{off:010d} 00000 n \n".encode("ascii"))

    buffer.write(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(buffer.getvalue())


def _write_simple_xlsx(path: Path, sheet_title: str, rows: list[list[str]]) -> None:
    """Write a valid OOXML .xlsx file using stdlib zipfile+XML (or openpyxl if present)."""
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        "</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{escape(sheet_title[:31])}" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )

    def _col_letter(idx: int) -> str:
        result = ""
        n = idx + 1
        while n > 0:
            n, rem = divmod(n - 1, 26)
            result = chr(65 + rem) + result
        return result

    row_xml_parts: list[str] = []
    for r_idx, row in enumerate(rows, start=1):
        cells_xml: list[str] = []
        for c_idx, val in enumerate(row):
            ref = f"{_col_letter(c_idx)}{r_idx}"
            cells_xml.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(val))}</t></is></c>')
        row_xml_parts.append(f'<row r="{r_idx}">{"".join(cells_xml)}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(row_xml_parts)}</sheetData>'
        "</worksheet>"
    )

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def _write_docx(path: Path, title: str, paragraphs: list[str]) -> None:
    doc = docx.Document()
    doc.add_heading(title, level=1)
    for p in paragraphs:
        doc.add_paragraph(p)
    doc.save(path)


def _write_csv(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerows(rows)


def _corpus_documents() -> list[dict]:
    """Return 55 structured multi-format document specifications."""
    docs: list[dict] = [
        # --- 15 TXT Documents ---
        {
            "filename": "doc_01_inverted_index_basics.txt",
            "format": "txt",
            "title": "Inverted Index Architecture in Information Retrieval",
            "paragraphs": [
                "An information retrieval system relies on an inverted index to map dictionary terms to postings lists of document identifiers.",
                "During end-to-end indexing, documents undergo tokenization, lowercasing, stop word removal, hyphen handling, and morphological normalization.",
                "Efficient postings intersection allows real-time boolean query evaluation across millions of full-text documents.",
            ],
        },
        {
            "filename": "doc_02_boolean_retrieval_models.txt",
            "format": "txt",
            "title": "Boolean Retrieval and Term-Document Incidence Matrices",
            "paragraphs": [
                "Classic boolean retrieval evaluates logical AND, OR, and NOT queries over sparse term-document incidence matrices.",
                "Because dense matrices waste memory on high-dimensional collections, search engines store sorted postings lists instead.",
                "University libraries adopted early boolean search engines before ranked vector space models became universal.",
            ],
        },
        {
            "filename": "doc_03_tfidf_vector_space.txt",
            "format": "txt",
            "title": "TF-IDF Weighting and Cosine Similarity Ranking",
            "paragraphs": [
                "The tf-idf weighting scheme balances local term frequency against inverse document frequency to rank relevant documents.",
                "By representing queries and documents as vectors in a high-dimensional space, cosine similarity measures angular proximity.",
                "Better weighting formulas and sublinear scaling consistently produce better retrieval precision on large-scale corpora.",
            ],
        },
        {
            "filename": "doc_04_porter_stemming_analysis.txt",
            "format": "txt",
            "title": "Porter Stemming Algorithm and Over-Stemming Tradeoffs",
            "paragraphs": [
                "The Porter stemming algorithm strips common suffixes such as -ing, -ed, -tion, and -ize using five sequential rule phases.",
                "While stemming reduces vocabulary size, aggressive stripping causes false conflation: university, universal, and universe collapse to the same stem.",
                "Similarly, organization and organic share a stem even though their domain meanings diverge in business and chemistry articles.",
            ],
        },
        {
            "filename": "doc_05_lemmatization_morphology.txt",
            "format": "txt",
            "title": "Dictionary-Based Lemmatization and Irregular Morphology",
            "paragraphs": [
                "Lemmatization maps inflected words to their canonical dictionary lemma using vocabulary lookup and morphological rules.",
                "Irregular forms such as indices to index, matrices to matrix, children to child, and mice to mouse are resolved cleanly.",
                "Unlike crude stemming, lemmatization preserves the distinction between policy and police or operating and opera.",
            ],
        },
        {
            "filename": "doc_06_biword_phrase_queries.txt",
            "format": "txt",
            "title": "Biword Indexing for Two-Word Phrase Search",
            "paragraphs": [
                "A biword index treats every consecutive pair of normalized tokens in a document as a single composite vocabulary entry.",
                "For two-word phrases, biword indexing returns exact matches quickly without scanning term positions inside postings.",
                "However, longer phrases like machine learning algorithms must be decomposed into overlapping biwords, creating false positives.",
            ],
        },
        {
            "filename": "doc_07_positional_index_design.txt",
            "format": "txt",
            "title": "Positional Index Structures and Proximity Search",
            "paragraphs": [
                "A positional index augments each document entry in a postings list with the exact integer offsets where the term occurs.",
                "During phrase query evaluation, the retrieval engine verifies that consecutive query terms appear at adjacent offsets.",
                "Positional indexes also support proximity operators such as finding information within five words of retrieval.",
            ],
        },
        {
            "filename": "doc_08_false_positive_biword_case1.txt",
            "format": "txt",
            "title": "Evaluating Biword Splits in Modern AI Systems",
            "paragraphs": [
                "Modern machine learning pipelines require careful feature engineering and clean validation splits before deployment.",
                "Separately, supervised learning algorithms optimize objective functions over labeled training batches.",
                "Notice that this document contains machine learning and learning algorithms separately, never the three-word phrase.",
            ],
        },
        {
            "filename": "doc_09_false_positive_biword_case2.txt",
            "format": "txt",
            "title": "Enterprise Search Pipelines and Document Management",
            "paragraphs": [
                "Advances in information retrieval enable fast discovery across technical manuals and corporate knowledge bases.",
                "Every enterprise retrieval system must balance index freshness, latency, and fault-tolerant storage.",
                "This article discusses information retrieval and a retrieval system independently without using the combined phrase.",
            ],
        },
        {
            "filename": "doc_10_bst_dictionary_lookup.txt",
            "format": "txt",
            "title": "Binary Search Trees for Vocabulary Dictionaries",
            "paragraphs": [
                "A binary search tree stores vocabulary terms in sorted key order with left and right child pointers.",
                "Lookup time depends directly on tree height: balanced trees achieve logarithmic search while skewed insertion degrades linearly.",
                "Dynamic updates in streaming search collections frequently alter tree balance unless rotations are performed.",
            ],
        },
        {
            "filename": "doc_11_btree_disk_indexing.txt",
            "format": "txt",
            "title": "B-Tree Indexing and Balanced Multi-Way Search",
            "paragraphs": [
                "A b-tree generalizes binary search trees by allowing each internal node to hold multiple sorted keys and child branches.",
                "Because b-tree height grows logarithmically with base equal to the branching factor, query search time remains predictable.",
                "Database engines and large-scale search dictionaries favor b-trees to minimize node traversals and disk page reads.",
            ],
        },
        {
            "filename": "doc_12_kgram_wildcard_queries.txt",
            "format": "txt",
            "title": "K-Gram Indexes and Wildcard Query Processing",
            "paragraphs": [
                "Wildcard queries allow users to search with prefix, suffix, or infix asterisks such as retri* or comp*ter.",
                "A k-gram index breaks dictionary terms into overlapping character sequences padded with boundary dollar markers.",
                "Intersecting postings for k-grams narrows candidate terms before regex post-filtering verifies the exact wildcard pattern.",
            ],
        },
        {
            "filename": "doc_13_edit_distance_levenshtein.txt",
            "format": "txt",
            "title": "Levenshtein Edit Distance for Spelling Correction",
            "paragraphs": [
                "Edit distance quantifies the minimum number of character insertions, deletions, and substitutions between two strings.",
                "Dynamic programming computes Levenshtein distance efficiently to correct misspelled queries like algoritm or retreival.",
                "Combining k-gram candidate generation with edit distance ranking accelerates real-time spelling correction.",
            ],
        },
        {
            "filename": "doc_14_soundex_phonetic_matching.txt",
            "format": "txt",
            "title": "Soundex Phonetic Hashing for Tolerant Retrieval",
            "paragraphs": [
                "Phonetic correction algorithms map words that sound alike to identical alphanumeric codes for tolerant retrieval.",
                "The Soundex algorithm retains the leading letter and encodes remaining consonants into six phonetic digit groups.",
                "Users searching for names or misspelled terms like algorythm or informashun still retrieve relevant records.",
            ],
        },
        {
            "filename": "doc_15_hyphenation_tokenization.txt",
            "format": "txt",
            "title": "Hyphen Handling and Compound Token Normalization",
            "paragraphs": [
                "State-of-the-art search engines must decide whether hyphenated compounds stay intact, split, or join together.",
                "Splitting on hyphens turns e-commerce and real-time into individual tokens, improving recall for partial queries.",
                "Consistent hyphen handling across indexing and query parsing prevents mismatch between full-text and phrase queries.",
            ],
        },
        # --- 10 PDF Documents ---
        {
            "filename": "doc_16_machine_learning_algorithms.pdf",
            "format": "pdf",
            "title": "Supervised Machine Learning Algorithms Overview",
            "paragraphs": [
                "Machine learning algorithms learn predictive patterns from historical observations without explicit hard-coded rules.",
                "Decision trees, support vector machines, random forests, and gradient boosting remain state-of-the-art for tabular tasks.",
                "Cross-validation and regularization prevent overfitting when training high-dimensional models.",
            ],
        },
        {
            "filename": "doc_17_neural_information_retrieval.pdf",
            "format": "pdf",
            "title": "Neural Information Retrieval and Dense Embeddings",
            "paragraphs": [
                "Dense retrieval encodes queries and passages into continuous embeddings using fine-tuned transformer encoders.",
                "Unlike purely lexical matching, semantic embeddings capture synonyms and cross-lingual conceptual similarity.",
                "Hybrid pipelines combine BM25 lexical scoring with neural reranking in an end-to-end information retrieval system.",
            ],
        },
        {
            "filename": "doc_18_natural_language_processing.pdf",
            "format": "pdf",
            "title": "Natural Language Processing Foundations",
            "paragraphs": [
                "Natural language processing bridges computational linguistics and statistical machine learning to parse human text.",
                "Core tasks include part-of-speech tagging, named entity recognition, syntactic parsing, and sentiment classification.",
                "High-quality lemmatization improves downstream natural language processing pipelines on morphologically rich text.",
            ],
        },
        {
            "filename": "doc_19_deep_neural_networks.pdf",
            "format": "pdf",
            "title": "Deep Neural Network Architectures for Vision and Text",
            "paragraphs": [
                "A deep neural network stacks multiple nonlinear layers to learn hierarchical feature representations from raw inputs.",
                "Convolutional architectures excel at image classification while self-attention transformers dominate sequence modeling.",
                "Backpropagation and adaptive optimizers train millions of parameters efficiently on parallel accelerators.",
            ],
        },
        {
            "filename": "doc_20_distributed_search_engines.pdf",
            "format": "pdf",
            "title": "Distributed Search Engines and Sharded Indexing",
            "paragraphs": [
                "Web-scale search engines partition inverted indexes across distributed shards for low-latency parallel query execution.",
                "A coordinator node broadcasts queries to leaf shards and merges top-k ranked postings using scatter-gather.",
                "Replication provides fault-tolerant availability when individual search nodes experience hardware failures.",
            ],
        },
        {
            "filename": "doc_21_page_rank_link_analysis.pdf",
            "format": "pdf",
            "title": "Link Analysis and PageRank Authority Scoring",
            "paragraphs": [
                "Web graph algorithms evaluate hyperlink topology to estimate document authority independent of query text.",
                "PageRank models a random surfer traversing hyperlinks with a teleportation damping factor.",
                "Combining authority scores with text relevance produces superior web search ranking quality.",
            ],
        },
        {
            "filename": "doc_22_query_expansion_relevance.pdf",
            "format": "pdf",
            "title": "Query Expansion and Pseudo-Relevance Feedback",
            "paragraphs": [
                "Short user queries often suffer from vocabulary mismatch against technical documents.",
                "Pseudo-relevance feedback extracts top-weighted terms from initial retrieved documents to expand the query vector.",
                "Rocchio feedback and synonym thesauri measurably raise recall on ambiguous search tasks.",
            ],
        },
        {
            "filename": "doc_23_evaluation_metrics_ir.pdf",
            "format": "pdf",
            "title": "Evaluating Retrieval Quality: Precision, Recall, and MAP",
            "paragraphs": [
                "Information retrieval evaluation measures both effectiveness and efficiency across benchmark query suites.",
                "Precision quantifies the fraction of retrieved documents that are relevant, while recall measures coverage.",
                "Mean Average Precision and Normalized Discounted Cumulative Gain reward ranking relevant items near the top.",
            ],
        },
        {
            "filename": "doc_24_stopword_zipf_law.pdf",
            "format": "pdf",
            "title": "Zipf Law and Stop Word Removal Strategies",
            "paragraphs": [
                "Zipf law observes that word frequency in natural text is inversely proportional to frequency rank.",
                "Removing high-frequency stop words such as the, is, at, and which shrinks postings lists significantly.",
                "However, phrase queries like to be or not to be require careful stop word retention in positional indexes.",
            ],
        },
        {
            "filename": "doc_25_false_positive_nlp_case3.pdf",
            "format": "pdf",
            "title": "Linguistic Corpus Design and Text Processing",
            "paragraphs": [
                "Studying natural language syntax requires annotated treebanks and carefully curated corpora.",
                "Automated language processing tools normalize punctuation, contractions, and Unicode accents.",
                "Because natural language and language processing appear in separate sentences, biword indexing triggers a false positive.",
            ],
        },
        # --- 10 DOCX Documents ---
        {
            "filename": "doc_26_relational_database_indexing.docx",
            "format": "docx",
            "title": "Relational Database Systems and B-Tree Storage",
            "paragraphs": [
                "Relational databases organize structured records into normalized tables queried through declarative SQL.",
                "B-tree and B+ tree indexes accelerate range scans and equality lookups on primary and secondary keys.",
                "Query optimizers estimate selectivity histograms before choosing index scans over sequential table scans.",
            ],
        },
        {
            "filename": "doc_27_nosql_document_stores.docx",
            "format": "docx",
            "title": "Document-Oriented NoSQL Databases and Full-Text Search",
            "paragraphs": [
                "Document stores persist semi-structured JSON payloads with flexible schemas suited for rapid iteration.",
                "Modern document databases embed inverted indexes to support real-time full-text filtering alongside attribute queries.",
                "Horizontal sharding scales write throughput across geographically distributed data centers.",
            ],
        },
        {
            "filename": "doc_28_bm25_probabilistic_retrieval.docx",
            "format": "docx",
            "title": "BM25 Probabilistic Ranking Function",
            "paragraphs": [
                "Okapi BM25 improves upon standard tf-idf by modeling term frequency saturation and document length normalization.",
                "Tuning parameters k1 and b adapts ranking behavior to short titles versus long research articles.",
                "BM25 remains a strong, interpretable baseline in every production information retrieval system.",
            ],
        },
        {
            "filename": "doc_29_text_clustering_kmeans.docx",
            "format": "docx",
            "title": "Document Clustering with K-Means and Topic Modeling",
            "paragraphs": [
                "Unsupervised clustering groups unlabeled documents into coherent topical collections using cosine distance.",
                "K-means iteratively assigns document vectors to nearest centroids and recomputes cluster means.",
                "Cluster-based pruning speeds up retrieval by searching only the closest topic clusters at query time.",
            ],
        },
        {
            "filename": "doc_30_text_classification_naive_bayes.docx",
            "format": "docx",
            "title": "Naive Bayes and SVM for Text Categorization",
            "paragraphs": [
                "Multinomial Naive Bayes computes posterior class probabilities assuming conditional independence of tokens.",
                "Linear Support Vector Machines achieve high accuracy on sparse high-dimensional bag-of-words features.",
                "Feature selection via chi-square and mutual information removes noisy vocabulary terms.",
            ],
        },
        {
            "filename": "doc_31_compression_varbyte_gamma.docx",
            "format": "docx",
            "title": "Index Compression: Variable Byte and Elias Gamma Codes",
            "paragraphs": [
                "Storing document IDs as gap differences enables compact variable-byte and Elias-gamma encoding.",
                "Smaller compressed postings fit comfortably inside RAM caches, drastically reducing retrieval latency.",
                "Front coding compresses dictionary strings by sharing common alphabetical prefixes across blocks.",
            ],
        },
        {
            "filename": "doc_32_web_crawling_architecture.docx",
            "format": "docx",
            "title": "Web Crawling Architecture and Duplicate Detection",
            "paragraphs": [
                "Polite web crawlers respect robots.txt directives and enforce per-host crawl-delay queues.",
                "Shingling and MinHash detect near-duplicate pages so search indexes avoid redundant storage.",
                "URL frontier prioritization schedules frequently updated news domains ahead of static archives.",
            ],
        },
        {
            "filename": "doc_33_knowledge_graphs_entity_search.docx",
            "format": "docx",
            "title": "Knowledge Graphs and Semantic Entity Retrieval",
            "paragraphs": [
                "Knowledge graphs represent entities and typed relationships as structured subject-predicate-object triples.",
                "Entity linking resolves ambiguous surface mentions in user queries to canonical graph nodes.",
                "Graph traversal complements keyword search when answering multi-hop factual questions.",
            ],
        },
        {
            "filename": "doc_34_cybersecurity_log_retrieval.docx",
            "format": "docx",
            "title": "Security Operations Log Search and Anomaly Detection",
            "paragraphs": [
                "Cybersecurity analysts query terabytes of firewall and authentication logs during incident investigations.",
                "Wildcard and regular-expression searches uncover suspicious IP patterns and malformed user agents.",
                "Fast inverted indexing turns raw security telemetry into actionable real-time threat intelligence.",
            ],
        },
        {
            "filename": "doc_35_cloud_native_microservices.docx",
            "format": "docx",
            "title": "Cloud-Native Microservices and API Gateways",
            "paragraphs": [
                "Cloud-native applications decompose monolithic services into containerized, independently deployable microservices.",
                "API gateways handle authentication, rate limiting, and distributed request tracing across service meshes.",
                "Automated observability pipelines aggregate metrics, logs, and traces for rapid root-cause analysis.",
            ],
        },
        # --- 10 XLSX Documents ---
        {
            "filename": "doc_36_ir_algorithms_benchmark.xlsx",
            "format": "xlsx",
            "sheet": "IR_Benchmarks",
            "rows": [
                ["Algorithm", "Index_Type", "Complexity", "Notes"],
                ["Boolean AND", "Inverted Index", "O(x + y)", "Fast postings merge on sorted document IDs"],
                ["Phrase Search", "Positional Index", "O(p1 + p2)", "Exact offset verification prevents false positives"],
                ["Biword Lookup", "Biword Index", "O(b1 + b2)", "Two-word exact match; longer phrases approximate"],
                ["TF-IDF Cosine", "Vector Space", "O(L)", "Ranked retrieval weighted by inverse document frequency"],
            ],
        },
        {
            "filename": "doc_37_stemming_vs_lemma_examples.xlsx",
            "format": "xlsx",
            "sheet": "Morphology",
            "rows": [
                ["Surface_Word", "Porter_Stem", "Lemma", "Linguistic_Observation"],
                ["university", "univers", "university", "Porter over-stems and merges with universe"],
                ["universe", "univers", "universe", "Lemmatization preserves distinct astronomy meaning"],
                ["organization", "organ", "organization", "Porter collides with biological organ"],
                ["indices", "indic", "index", "Lemmatization resolves irregular Latin plural cleanly"],
                ["better", "better", "good", "Irregular comparative adjective mapped to base lemma"],
            ],
        },
        {
            "filename": "doc_38_tree_structures_comparison.xlsx",
            "format": "xlsx",
            "sheet": "Dictionary_Trees",
            "rows": [
                ["Structure", "Search_Complexity", "Height_Bound", "Best_Use_Case"],
                ["Binary Search Tree", "O(log V) avg / O(V) worst", "Unbounded if skewed", "In-memory small dynamic dictionaries"],
                ["Balanced AVL Tree", "O(log V) worst", "1.44 log2(V)", "Strict in-memory lookup latency bounds"],
                ["B-Tree (order t)", "O(t log_t V)", "log_t((V+1)/2)", "Large disk-backed or cache-aligned dictionaries"],
                ["Hash Table", "O(1) expected", "N/A", "Exact lookup without prefix or range queries"],
            ],
        },
        {
            "filename": "doc_39_tolerant_retrieval_cases.xlsx",
            "format": "xlsx",
            "sheet": "Tolerant_Cases",
            "rows": [
                ["Imperfect_Query", "Error_Type", "Target_Term", "Recommended_Technique"],
                ["retreival", "Transposition typo", "retrieval", "Levenshtein Edit Distance + K-gram filter"],
                ["algorythm", "Phonetic spelling", "algorithm", "Soundex phonetic hash + edit distance"],
                ["informashun", "Phonetic variant", "information", "Soundex code I516 phonetic matching"],
                ["retri*", "Prefix wildcard", "retrieval/retrieve", "Permuterm or 2-gram index expansion"],
                ["comp*ter", "Infix wildcard", "computer", "K-gram intersection and regex match"],
            ],
        },
        {
            "filename": "doc_40_preprocessing_pipeline_stats.xlsx",
            "format": "xlsx",
            "sheet": "Pipeline_Metrics",
            "rows": [
                ["Stage", "Description", "Vocabulary_Effect", "Retrieval_Impact"],
                ["Tokenization", "Split text into normalized units", "Defines base term set", "Enables inverted index creation"],
                ["Lowercasing", "Fold uppercase to lowercase", "Reduces duplicate case variants", "Improves recall significantly"],
                ["Stop Word Removal", "Filter high-frequency function words", "Shrinks index size 25-40%", "Speeds up boolean and ranked queries"],
                ["Hyphen Handling", "Split or normalize hyphenated tokens", "Exposes component subwords", "Matches real-time and real time uniformly"],
            ],
        },
        {
            "filename": "doc_41_nlp_datasets_catalog.xlsx",
            "format": "xlsx",
            "sheet": "Datasets",
            "rows": [
                ["Dataset_Name", "Domain", "Size", "Primary_Task"],
                ["Cranfield", "Aerodynamics", "1400 docs", "Classic information retrieval system evaluation"],
                ["TREC Robust04", "News Wire", "528000 docs", "Ad-hoc retrieval and query expansion benchmarking"],
                ["MS MARCO", "Web Passages", "8.8M passages", "Neural passage ranking and dense retrieval"],
                ["SQuAD 2.0", "Wikipedia", "150000 questions", "Extractive question answering and reading comprehension"],
            ],
        },
        {
            "filename": "doc_42_database_engines_matrix.xlsx",
            "format": "xlsx",
            "sheet": "Databases",
            "rows": [
                ["Engine", "Data_Model", "Index_Implementation", "Strengths"],
                ["PostgreSQL", "Relational", "B-Tree + GIN inverted index", "ACID transactions and built-in full-text search"],
                ["Elasticsearch", "Document", "Lucene inverted + FST + BKD", "Distributed near real-time search and analytics"],
                ["SQLite", "Embedded SQL", "B-Tree + FTS5", "Zero-configuration local full-text retrieval"],
                ["Redis", "Key-Value", "Hash + Skip List + RediSearch", "Sub-millisecond in-memory caching and lookup"],
            ],
        },
        {
            "filename": "doc_43_cybersecurity_controls.xlsx",
            "format": "xlsx",
            "sheet": "Security_Controls",
            "rows": [
                ["Control", "Category", "Mechanism", "Outcome"],
                ["Zero Trust Auth", "Access Control", "Continuous identity verification", "Prevents lateral network movement"],
                ["TLS Encryption", "Transport Security", "Public-key cryptographic handshake", "Protects data in transit across networks"],
                ["Input Sanitization", "Application Security", "Parameterized SQL and escaping", "Mitigates injection and XSS attacks"],
                ["SIEM Correlation", "Monitoring", "Real-time log indexing and alerting", "Accelerates security incident response"],
            ],
        },
        {
            "filename": "doc_44_ml_hyperparameters_guide.xlsx",
            "format": "xlsx",
            "sheet": "Hyperparameters",
            "rows": [
                ["Model", "Key_Parameter", "Typical_Range", "Effect"],
                ["Random Forest", "n_estimators", "100 to 500", "Reduces variance across ensemble decision trees"],
                ["Gradient Boosting", "learning_rate", "0.01 to 0.2", "Controls shrinkage per boosting iteration"],
                ["SVM", "C regularization", "0.1 to 100", "Balances margin width against classification error"],
                ["BM25", "k1 saturation", "1.2 to 2.0", "Controls diminishing returns of repeated term frequency"],
            ],
        },
        {
            "filename": "doc_45_false_positive_biword_matrix.xlsx",
            "format": "xlsx",
            "sheet": "Biword_Analysis",
            "rows": [
                ["Document_Topic", "Sentence_One", "Sentence_Two", "Biword_Observation"],
                ["Deep Architecture", "Deep neural models extract rich visual representations.", "Each neural network layer applies nonlinear activation.", "Contains deep neural and neural network separately without deep neural network"],
                ["Distributed Storage", "A distributed database partitions rows across regions.", "Each database system enforces write-ahead logging.", "Contains distributed database and database system without distributed database system"],
            ],
        },
        # --- 10 CSV Documents ---
        {
            "filename": "doc_46_search_engine_components.csv",
            "format": "csv",
            "rows": [
                ["Component", "Role", "Details"],
                ["Crawler", "Content Acquisition", "Fetches web pages and respects crawl politeness policies"],
                ["Parser", "Document Extraction", "Extracts clean text from PDF, Word, Excel, and HTML files"],
                ["Indexer", "Index Construction", "Builds inverted, biword, positional, and k-gram indexes"],
                ["Query Processor", "Ranking", "Parses queries, corrects typos, and scores matching documents"],
            ],
        },
        {
            "filename": "doc_47_tokenization_edge_cases.csv",
            "format": "csv",
            "rows": [
                ["Input_Text", "Tokenization_Challenge", "Normalized_Output"],
                ["state-of-the-art", "Multi-hyphen compound", "state of the art or stateoftheart"],
                ["U.S.A. / Ph.D.", "Acronyms with periods", "usa / phd normalized consistently"],
                ["O'Reilly / don't", "Apostrophes and clitics", "oreilly / do not or dont"],
                ["C++ / C#", "Programming symbols", "Special handling preserves domain tokens"],
            ],
        },
        {
            "filename": "doc_48_cloud_storage_tiers.csv",
            "format": "csv",
            "rows": [
                ["Tier", "Latency", "Cost_Profile", "IR_Use_Case"],
                ["NVMe SSD", "Microseconds", "High", "Active inverted index and B-tree dictionary nodes"],
                ["Standard SSD", "Milliseconds", "Medium", "Stored document snippets and positional postings"],
                ["Object Storage", "Tens of ms", "Low", "Cold archival datasets and raw PDF collections"],
            ],
        },
        {
            "filename": "doc_49_ir_research_papers.csv",
            "format": "csv",
            "rows": [
                ["Year", "Paper_Topic", "Contribution"],
                ["1975", "Vector Space Model", "Salton introduced tf-idf weighting and cosine similarity"],
                ["1980", "Porter Stemmer", "Martin Porter published suffix-stripping algorithm for English"],
                ["1994", "Okapi BM25", "Robertson formulated probabilistic length-normalized ranking"],
                ["1998", "PageRank", "Brin and Page ranked web pages using link graph authority"],
                ["2018", "BERT Reranking", "Contextual transformers transformed semantic information retrieval"],
            ],
        },
        {
            "filename": "doc_50_operating_systems_concepts.csv",
            "format": "csv",
            "rows": [
                ["Concept", "Subsystem", "Description"],
                ["Virtual Memory", "Memory Management", "Maps process virtual pages to physical RAM frames via page tables"],
                ["Process Scheduling", "CPU Scheduler", "Allocates time slices fairly across runnable operating system threads"],
                ["Page Cache", "File System", "Caches frequently read B-tree index blocks in memory"],
                ["Opera vs Operating", "Morphology Note", "Lemmatization keeps opera distinct from operating system"],
            ],
        },
        {
            "filename": "doc_51_computer_networks_protocols.csv",
            "format": "csv",
            "rows": [
                ["Protocol", "Layer", "Purpose"],
                ["TCP", "Transport", "Reliable ordered byte-stream delivery with congestion control"],
                ["HTTP/2", "Application", "Multiplexed binary framing for low-latency web search APIs"],
                ["DNS", "Application", "Hierarchical distributed lookup mapping hostnames to IP addresses"],
                ["QUIC", "Transport", "Encrypted UDP-based transport reducing connection handshake latency"],
            ],
        },
        {
            "filename": "doc_52_software_engineering_testing.csv",
            "format": "csv",
            "rows": [
                ["Test_Type", "Scope", "Verification_Goal"],
                ["Unit Test", "Single Function", "Verifies Porter stemmer, edit distance, and B-tree split invariants"],
                ["Integration Test", "Pipeline", "Validates end-to-end document ingestion through query ranking"],
                ["Regression Test", "Full Suite", "Ensures new optimizations preserve retrieval precision and recall"],
            ],
        },
        {
            "filename": "doc_53_data_structures_complexity.csv",
            "format": "csv",
            "rows": [
                ["Structure", "Insert", "Search", "Notes"],
                ["Binary Search Tree", "O(h)", "O(h)", "Height h equals log V when balanced, V when skewed"],
                ["B-Tree", "O(t log_t V)", "O(t log_t V)", "Guaranteed balanced height for reliable query search time"],
                ["Trie", "O(L)", "O(L)", "Prefix tree proportional to word length L"],
            ],
        },
        {
            "filename": "doc_54_ai_ethics_governance.csv",
            "format": "csv",
            "rows": [
                ["Principle", "Policy_Area", "Implementation"],
                ["Fairness", "Algorithmic Bias", "Audit search ranking outputs across demographic groups"],
                ["Transparency", "Explainability", "Display matched terms, scores, and intermediate retrieval steps"],
                ["Privacy", "Data Governance", "Enforce access controls and audit police vs policy distinctions"],
            ],
        },
        {
            "filename": "doc_55_open_source_ir_tools.csv",
            "format": "csv",
            "rows": [
                ["Tool", "Language", "Capabilities"],
                ["Apache Lucene", "Java", "High-performance inverted index, positional search, and BM25"],
                ["Whoosh", "Python", "Pure-Python full-text indexing and wildcard query engine"],
                ["FAISS", "C++/Python", "Billion-scale dense vector similarity search with GPU acceleration"],
                ["Streamlit", "Python", "Interactive web front end for end-to-end IR experimentation"],
            ],
        },
    ]
    return docs


def generate_dataset(output_dir: Path | None = None) -> list[Path]:
    target = output_dir or (Path(__file__).resolve().parent / "dataset")
    target.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    for spec in _corpus_documents():
        out_path = target / spec["filename"]
        fmt = spec["format"]
        if fmt == "txt":
            text = f"Title: {spec['title']}\n\n" + "\n\n".join(spec["paragraphs"]) + "\n"
            out_path.write_text(text, encoding="utf-8")
        elif fmt == "pdf":
            _write_simple_pdf(out_path, spec["title"], spec["paragraphs"])
        elif fmt == "docx":
            _write_docx(out_path, spec["title"], spec["paragraphs"])
        elif fmt == "xlsx":
            _write_simple_xlsx(out_path, spec.get("sheet", "Sheet1"), spec["rows"])
        elif fmt == "csv":
            _write_csv(out_path, spec["rows"])
        created.append(out_path)

    return created


if __name__ == "__main__":
    paths = generate_dataset()
    print(f"Generated {len(paths)} dataset files in {paths[0].parent}")
