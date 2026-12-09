# End-to-End Information Retrieval System (Streamlit)

**Course:** BITS Pilani WILP — Information Retrieval (`AIMLCZG537 / DSECLZG537`, S1-26)  
**Assignment:** Assignment 1 (End-to-End IR System in Streamlit)

---

## Project Structure

```text
ir-assignment-dec13/
├── app.py                     # Main Streamlit interactive front-end application
├── file_parsers.py            # Multi-format parser (.txt, .pdf, .docx, .xlsx, .csv, .md, .json, .zip)
├── ir_preprocessing.py        # Tokenization, lowercasing, hyphen handling, stop words, Porter stemmer, lemmatizer, inverted index, TF-IDF
├── ir_indexes.py              # Biword index, Positional index, proximity search, false positive detector
├── ir_trees.py                # Binary Search Tree (BST) and B-Tree dictionary implementations & benchmarks
├── ir_tolerant.py             # Wildcard (Permuterm & K-Gram), Levenshtein Edit Distance, Spelling & Soundex Phonetic retrieval
├── dataset_generator.py       # Generates the 55-document multi-format dataset
├── dataset/                   # 55 multi-format documents (15 .txt, 10 .pdf, 10 .docx, 10 .xlsx, 10 .csv)
├── tests/test_ir_system.py    # Unit tests and Streamlit AppTest integration tests
├── .streamlit/config.toml     # Streamlit theme configuration
├── requirements.txt           # Python dependencies
├── REPORT.md                  # Full assignment report with experimental tables, inferences & Virtual Lab notes
└── README.md                  # Setup and run instructions
```

---

## Steps to Install Dependencies

1. *(Optional)* Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS (BITS Virtual Lab):
   source .venv/bin/activate
   ```

2. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```
   > **Offline / Minimal Environment Note:** `file_parsers.py` includes built-in pure-Python fallbacks for `.xlsx` and `.pdf`, and all NLP/IR modules (`PorterStemmer`, `MorphologicalLemmatizer`, `BTree`, `BinarySearchTree`, `PermutermIndex`, `KGramIndex`, `SoundexIndex`, `levenshtein_distance`) are pure Python with zero external corpus downloads required.

---

## Command to Run the App

```bash
streamlit run app.py
```

If running on a remote Virtual Lab or headless browser, specify port/address as needed:
```bash
streamlit run app.py --server.port 8501
```

---

## Running Automated Verification Tests

```bash
python -m unittest -v tests/test_ir_system.py
```
