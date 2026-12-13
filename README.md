# End-to-End Information Retrieval System (Streamlit)

**Course:** BITS Pilani WILP — Information Retrieval (`AIMLCZG537 / DSECLZG537`, S1-26)  
**Assignment:** Assignment 1 (End-to-End IR System in Streamlit)  
**Group:** 23  
**Live Streamlit App:** https://ir-assignment-1-group-23.streamlit.app/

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

## Project Structure

```text
ir-assignment-dec13/
├── app.py                     # Self-contained Streamlit application (ingestion, preprocessing, indexes, trees, tolerant retrieval)
├── requirements.txt           # Python dependencies
├── dataset/                   # 55 multi-format documents (15 .txt, 10 .pdf, 10 .docx, 10 .xlsx, 10 .csv)
├── demo_evidence/             # Screenshots / short screen recording of the running Streamlit application
├── REPORT.pdf                 # Full assignment report with Virtual Lab implementation, experimental tables & inferences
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
   > **Offline / Minimal Environment Note:** `app.py` includes built-in pure-Python fallbacks for `.xlsx` and `.pdf`, and all NLP/IR components (`PorterStemmer`, `MorphologicalLemmatizer`, `BTree`, `BinarySearchTree`, `PermutermIndex`, `KGramIndex`, `SoundexIndex`, `levenshtein_distance`) are pure Python with zero external corpus downloads required.

---

## Command to Run the App

- **Live Deployed App:** https://ir-assignment-1-group-23.streamlit.app/

Run locally or in the Virtual Lab:
```bash
streamlit run app.py
```

If running on a remote Virtual Lab or headless browser, specify port/address as needed:
```bash
streamlit run app.py --server.port 8501
```