"""Comprehensive automated tests for the IR system and Streamlit AppTest."""

from __future__ import annotations

import io
import unittest
import zipfile
from collections import Counter
from pathlib import Path

from streamlit.testing.v1 import AppTest

from file_parsers import load_directory_dataset, parse_uploaded_files
from ir_indexes import build_phrase_indexes, find_biword_false_positives
from ir_preprocessing import (
    PreprocessConfig,
    build_inverted_index,
    compare_stemming_vs_lemmatization,
    tfidf_search,
    trace_preprocessing,
)
from ir_tolerant import (
    TolerantRetrievalEngine,
    levenshtein_distance,
    levenshtein_matrix,
    run_tolerant_experiments,
    soundex_code,
)
from ir_trees import BTree, BinarySearchTree, benchmark_tree_queries, build_dictionary_trees

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"


class TestIRSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.docs = load_directory_dataset(DATASET_DIR)
        cls.docs_by_id = {d.doc_id: d for d in cls.docs}

    def test_dataset_count_and_formats(self) -> None:
        self.assertGreaterEqual(len(self.docs), 50)
        self.assertEqual(len(self.docs), 55)
        counts = Counter(d.file_type for d in self.docs)
        self.assertEqual(counts, {"TXT": 15, "PDF": 10, "DOCX": 10, "XLSX": 10, "CSV": 10})
        for d in self.docs:
            self.assertTrue(len(d.text) > 30, f"Document {d.filename} is unexpectedly short")

    def test_zip_upload_parsing(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("sample_a.txt", "Information retrieval uses inverted index structures.")
            zf.writestr("sample_b.csv", "term,weight\nalgorithm,0.95\n")
        parsed = parse_uploaded_files([("bundle.zip", buf.getvalue())])
        self.assertEqual(len(parsed), 2)
        self.assertEqual([p.file_type for p in parsed], ["TXT", "CSV"])

    def test_preprocessing_and_hyphen_modes(self) -> None:
        text = "State-of-the-art real-time University Matrices!"
        tr_split = trace_preprocessing(text, PreprocessConfig(True, True, "split", "lemmatize"))
        self.assertIn("real", tr_split["after_hyphen"])
        self.assertIn("time", tr_split["after_hyphen"])
        self.assertIn("matrix", tr_split["final_tokens"])
        self.assertIn("university", tr_split["final_tokens"])

        tr_join = trace_preprocessing(text, PreprocessConfig(True, True, "join", "none"))
        self.assertIn("realtime", tr_join["after_hyphen"])

        tr_keep = trace_preprocessing(text, PreprocessConfig(True, True, "keep", "none"))
        self.assertIn("real-time", tr_keep["after_hyphen"])

        tr_both = trace_preprocessing(text, PreprocessConfig(True, True, "both", "none"))
        self.assertIn("realtime", tr_both["after_hyphen"])
        self.assertIn("real", tr_both["after_hyphen"])

    def test_stemming_vs_lemmatization(self) -> None:
        comp = compare_stemming_vs_lemmatization(self.docs)
        self.assertEqual(len(comp["summary"]), 3)
        self.assertGreater(comp["stem_collisions"], 0)
        self.assertEqual(comp["lemma_collisions"], 0)
        self.assertEqual(comp["winner"], "Lemmatization")

        idx = build_inverted_index(self.docs, PreprocessConfig(True, True, "split", "lemmatize"))
        hits = tfidf_search("inverted index", idx, self.docs_by_id, PreprocessConfig(True, True, "split", "lemmatize"))
        self.assertGreater(len(hits), 0)

    def test_phrase_indexes_and_false_positives(self) -> None:
        cfg = PreprocessConfig(True, False, "split", "none")
        bw, pos = build_phrase_indexes(self.docs, cfg)
        fps = find_biword_false_positives(self.docs_by_id, bw, pos, cfg)
        self.assertGreaterEqual(len(fps), 3)
        for fp in fps:
            self.assertGreater(fp["Biword Hits"], fp["Positional Hits"])
            self.assertGreater(fp["False Positives"], 0)

        prox = pos.search_proximity("information", "retrieval", max_distance=3)
        self.assertGreater(len(prox["doc_ids"]), 0)

    def test_bst_and_btree_structures(self) -> None:
        idx = build_inverted_index(self.docs, PreprocessConfig(True, True, "split", "lemmatize"))
        for order in ("corpus", "shuffled", "sorted"):
            bundle = build_dictionary_trees(idx, btree_t=4, insertion_order=order)
            bst: BinarySearchTree = bundle["bst"]
            btree: BTree = bundle["btree"]
            self.assertEqual(bst.size, idx.vocab_size)
            self.assertEqual(btree.stats()["size"], idx.vocab_size)
            for term in list(idx.postings.keys())[:50]:
                ok1, p1, _ = bst.search(term)
                ok2, p2, _, _ = btree.search(term)
                self.assertTrue(ok1)
                self.assertTrue(ok2)
                self.assertEqual(p1, p2)

        bundle = build_dictionary_trees(idx, btree_t=4, insertion_order="corpus")
        bench = benchmark_tree_queries(
            bundle["bst"],
            bundle["btree"],
            [("algorithm", ["algorithm"]), ("missingtermxyz", ["missingtermxyz"])],
            repeats=50,
        )
        self.assertEqual(len(bench["rows"]), 2)
        self.assertGreater(bench["rows"][0]["Docs Matched"], 0)
        self.assertEqual(bench["rows"][1]["Docs Matched"], 0)

    def test_tolerant_retrieval_all_five_methods(self) -> None:
        self.assertEqual(levenshtein_distance("retreval", "retrieval"), 1)
        self.assertEqual(levenshtein_distance("retreival", "retrieval"), 2)
        dp = levenshtein_matrix("cat", "cut")
        self.assertEqual(dp[-1][-1], 1)
        self.assertEqual(soundex_code("algorithm"), soundex_code("algorythm"))

        idx = build_inverted_index(self.docs, PreprocessConfig(True, True, "split", "none"))
        eng = TolerantRetrievalEngine.from_index(idx, k=2)

        wc_kg = eng.resolve_wildcard("comp*ter", method="kgram")
        wc_pm = eng.resolve_wildcard("comp*ter", method="permuterm")
        self.assertIn("computer", wc_kg["matched_terms"])
        self.assertEqual(wc_kg["matched_terms"], wc_pm["matched_terms"])

        ed = eng.resolve_edit_distance("algorthm", max_dist=2)
        self.assertEqual(ed["best_term"], "algorithm")

        sp = eng.resolve_spelling("databse serch", max_dist=2)
        self.assertEqual(sp["corrected_query"], "database search")
        self.assertGreater(len(sp["doc_ids"]), 0)

        ph = eng.resolve_phonetic("securitee")
        self.assertIn("security", ph["matched_terms"])

        exp = run_tolerant_experiments(eng)
        self.assertEqual(len(exp), 9)
        self.assertTrue(all(r["Docs Retrieved"] > 0 for r in exp))

    def test_streamlit_app_renders_cleanly(self) -> None:
        # 1. Verify initial upload-only state renders cleanly without loading any bundled dataset
        at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"Streamlit App raised exception on empty state: {at.exception}")
        self.assertEqual(len(at.metric), 0)

        # 2. Simulate customer uploading dataset files via session_state and verify all tabs
        sample_blobs = [
            (p.name, p.read_bytes())
            for p in sorted(DATASET_DIR.iterdir())
            if p.is_file()
        ]
        at.session_state["uploaded_file_blobs"] = sample_blobs
        at.run()
        self.assertFalse(at.exception, f"Streamlit App raised exception after upload: {at.exception}")
        self.assertGreaterEqual(len(at.metric), 5)
        self.assertGreaterEqual(len(at.dataframe), 5)

        # Interact with preprocessing / tree widgets and rerun
        at.selectbox(key="opt_norm").set_value("stem").run()
        self.assertFalse(at.exception)
        at.selectbox(key="tree_insert_order").set_value("sorted").run()
        self.assertFalse(at.exception)

    def test_custom_tabular_csv_dataset_end_to_end(self) -> None:
        # Simulate uploading a single multi-row CSV dataset from an unrelated domain (astronomy)
        rows = ["title,body"]
        for i in range(1, 16):
            if i == 5:
                rows.append(
                    f"Doc {i},Solar telescopes observe coronal flares. Later orbital flares affect radio telescopes."
                )
            else:
                rows.append(
                    f"Astronomy Article {i},Deep space telescopes studying galactic nebulae and planetary orbits number {i}."
                )
        csv_bytes = "\n".join(rows).encode("utf-8")
        docs = parse_uploaded_files([("astronomy_dataset.csv", csv_bytes)], tabular_mode="auto")
        self.assertEqual(len(docs), 15)

        cfg = PreprocessConfig(True, True, "split", "lemmatize")
        idx = build_inverted_index(docs, cfg)
        self.assertGreater(idx.vocab_size, 10)

        comp = compare_stemming_vs_lemmatization(docs)
        self.assertEqual(len(comp["summary"]), 3)
        self.assertGreater(len(comp["word_examples"]), 0)

        bw, pos = build_phrase_indexes(docs, PreprocessConfig(True, False, "split", "none"))
        tol = TolerantRetrievalEngine.from_index(build_inverted_index(docs, PreprocessConfig(True, True, "split", "none")), k=2)
        exp = run_tolerant_experiments(tol)
        self.assertEqual(len(exp), 9)
        self.assertGreater(sum(1 for r in exp if r["Docs Retrieved"] > 0), 5)


if __name__ == "__main__":
    unittest.main()
