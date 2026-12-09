"""Tolerant Retrieval module:
1. Wildcard queries (Permuterm Index)
2. K-gram index (Jaccard & wildcard expansion)
3. Edit distance correction (Levenshtein DP distance + matrix)
4. Spelling correction (K-gram + Edit Distance + corpus frequency ranking)
5. Phonetic correction (Soundex hashing)
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass

from ir_preprocessing import InvertedIndex


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance between strings a and b."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def levenshtein_matrix(a: str, b: str) -> list[list[int]]:
    """Return full (len(a)+1) x (len(b)+1) Levenshtein DP matrix for visualization."""
    rows, cols = len(a) + 1, len(b) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp


def soundex_code(word: str) -> str:
    """Compute 4-character American Soundex phonetic code."""
    cleaned = re.sub(r"[^a-zA-Z]", "", word).upper()
    if not cleaned:
        return "0000"

    mapping = {
        "B": "1", "F": "1", "P": "1", "V": "1",
        "C": "2", "G": "2", "J": "2", "K": "2", "Q": "2", "S": "2", "X": "2", "Z": "2",
        "D": "3", "T": "3",
        "L": "4",
        "M": "5", "N": "5",
        "R": "6",
    }

    first_letter = cleaned[0]
    digits: list[str] = []
    prev_code = mapping.get(first_letter, "")

    for ch in cleaned[1:]:
        code = mapping.get(ch, "")
        if code:
            if code != prev_code:
                digits.append(code)
        elif ch not in ("H", "W"):
            # Vowels separate identical consonant codes
            prev_code = ""
            continue
        prev_code = code

    padded = (first_letter + "".join(digits) + "000")[:4]
    return padded


@dataclass
class PermutermIndex:
    """Permuterm index storing all rotations of term$ for wildcard search."""

    rotations: list[tuple[str, str]]  # sorted (rotation, original_term)
    build_time_ms: float

    @classmethod
    def build(cls, vocab: list[str]) -> PermutermIndex:
        t0 = time.perf_counter()
        pairs: list[tuple[str, str]] = []
        for term in vocab:
            padded = term + "$"
            for i in range(len(padded)):
                pairs.append((padded[i:] + padded[:i], term))
        pairs.sort(key=lambda x: x[0])
        return cls(rotations=pairs, build_time_ms=(time.perf_counter() - t0) * 1000.0)

    def search_wildcard(self, pattern: str) -> list[str]:
        pat = pattern.lower().strip()
        if not pat:
            return []
        if "*" not in pat:
            return [t for _, t in self.rotations if t == pat][:1]

        parts = pat.split("*")
        # Rotate pattern so the wildcard '*' sits at the end for prefix lookup:
        # e.g., X*Y -> Y$X*
        if len(parts) == 2:
            prefix_query = parts[1] + "$" + parts[0]
        else:
            # Multi-wildcard: anchor on last*first segment then regex-filter
            prefix_query = parts[-1] + "$" + parts[0]

        regex = re.compile("^" + ".*".join(re.escape(p) for p in parts) + "$")
        matched: set[str] = set()
        for rot, term in self.rotations:
            if rot.startswith(prefix_query) and regex.match(term):
                matched.add(term)
        return sorted(matched)


@dataclass
class KGramIndex:
    """Character k-gram index supporting wildcard queries and spelling candidates."""

    k: int
    gram_map: dict[str, list[str]]
    term_grams: dict[str, set[str]]
    build_time_ms: float

    @staticmethod
    def extract_grams(term: str, k: int) -> list[str]:
        padded = f"${term}$"
        if len(padded) < k:
            return [padded]
        return [padded[i : i + k] for i in range(len(padded) - k + 1)]

    @classmethod
    def build(cls, vocab: list[str], k: int = 2) -> KGramIndex:
        t0 = time.perf_counter()
        gram_sets: dict[str, set[str]] = defaultdict(set)
        term_grams: dict[str, set[str]] = {}
        for term in vocab:
            grams = cls.extract_grams(term, k)
            term_grams[term] = set(grams)
            for g in grams:
                gram_sets[g].add(term)
        gram_map = {g: sorted(terms) for g, terms in sorted(gram_sets.items())}
        return cls(
            k=k,
            gram_map=gram_map,
            term_grams=term_grams,
            build_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def search_wildcard(self, pattern: str) -> tuple[list[str], list[str]]:
        """Return (matched_terms, kgrams_queried)."""
        pat = pattern.lower().strip()
        if not pat:
            return [], []

        padded = f"${pat}$"
        segments = [seg for seg in padded.split("*") if len(seg) >= self.k]
        required_grams: list[str] = []
        for seg in segments:
            for i in range(len(seg) - self.k + 1):
                required_grams.append(seg[i : i + self.k])

        if required_grams:
            lists = [set(self.gram_map.get(g, ())) for g in required_grams]
            candidates = set.intersection(*lists) if lists else set()
        else:
            candidates = set(self.term_grams.keys())

        regex = re.compile("^" + ".*".join(re.escape(p) for p in pat.split("*")) + "$")
        matched = sorted(t for t in candidates if regex.match(t))
        return matched, required_grams

    def spelling_candidates(self, query_word: str, min_jaccard: float = 0.15) -> list[tuple[str, float]]:
        q = query_word.lower().strip()
        q_grams = set(self.extract_grams(q, self.k))
        if not q_grams:
            return []

        counts: dict[str, int] = defaultdict(int)
        for g in q_grams:
            for term in self.gram_map.get(g, ()):
                counts[term] += 1

        scored: list[tuple[str, float]] = []
        for term, inter in counts.items():
            t_grams = self.term_grams[term]
            union = len(q_grams) + len(t_grams) - inter
            jaccard = inter / union if union > 0 else 0.0
            if jaccard >= min_jaccard:
                scored.append((term, jaccard))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored


@dataclass
class SoundexIndex:
    """Maps 4-char Soundex codes to matching vocabulary terms."""

    code_map: dict[str, list[str]]
    build_time_ms: float

    @classmethod
    def build(cls, vocab: list[str]) -> SoundexIndex:
        t0 = time.perf_counter()
        groups: dict[str, set[str]] = defaultdict(set)
        for term in vocab:
            if term.isalpha():
                groups[soundex_code(term)].add(term)
        code_map = {code: sorted(terms) for code, terms in sorted(groups.items())}
        return cls(code_map=code_map, build_time_ms=(time.perf_counter() - t0) * 1000.0)

    def lookup(self, word: str) -> tuple[str, list[str]]:
        code = soundex_code(word)
        return code, self.code_map.get(code, [])


@dataclass
class TolerantRetrievalEngine:
    """Unified tolerant retrieval engine combining all 5 techniques."""

    index: InvertedIndex
    vocab: list[str]
    term_corpus_freq: dict[str, int]
    permuterm: PermutermIndex
    kgram: KGramIndex
    soundex: SoundexIndex

    @classmethod
    def from_index(cls, index: InvertedIndex, k: int = 2) -> TolerantRetrievalEngine:
        vocab = sorted(index.postings.keys())
        term_corpus_freq = {
            term: sum(doc_tf.values())
            for term, doc_tf in index.term_freqs.items()
        }
        return cls(
            index=index,
            vocab=vocab,
            term_corpus_freq=term_corpus_freq,
            permuterm=PermutermIndex.build(vocab),
            kgram=KGramIndex.build(vocab, k=k),
            soundex=SoundexIndex.build(vocab),
        )

    def resolve_wildcard(self, pattern: str, method: str = "kgram") -> dict:
        t0 = time.perf_counter_ns()
        if method == "permuterm":
            terms = self.permuterm.search_wildcard(pattern)
            grams = []
        else:
            terms, grams = self.kgram.search_wildcard(pattern)

        docs: set[int] = set()
        for t in terms:
            docs.update(self.index.postings.get(t, ()))
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        return {
            "pattern": pattern,
            "method": method,
            "kgrams_used": grams,
            "matched_terms": terms,
            "doc_ids": sorted(docs),
            "time_us": round(elapsed_us, 2),
        }

    def resolve_edit_distance(self, word: str, max_dist: int = 2, top_n: int = 8) -> dict:
        t0 = time.perf_counter_ns()
        q = word.lower().strip()
        ranked: list[tuple[int, int, str]] = []
        for term in self.vocab:
            if abs(len(term) - len(q)) > max_dist:
                continue
            d = levenshtein_distance(q, term)
            if d <= max_dist:
                ranked.append((d, -self.term_corpus_freq.get(term, 0), term))
        ranked.sort()
        top_matches = [
            {
                "term": term,
                "edit_distance": dist,
                "corpus_freq": -neg_freq,
                "doc_count": len(self.index.postings.get(term, ())),
            }
            for dist, neg_freq, term in ranked[:top_n]
        ]
        docs: set[int] = set()
        if top_matches:
            best_term = top_matches[0]["term"]
            docs.update(self.index.postings.get(best_term, ()))
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        return {
            "query": q,
            "candidates": top_matches,
            "best_term": top_matches[0]["term"] if top_matches else None,
            "doc_ids": sorted(docs),
            "time_us": round(elapsed_us, 2),
        }

    def resolve_spelling(self, query: str, max_dist: int = 2) -> dict:
        """Correct multi-word query using K-gram candidate pruning + Edit Distance + Frequency."""
        t0 = time.perf_counter_ns()
        words = re.findall(r"[A-Za-z0-9]+", query.lower())
        corrections: list[dict] = []
        corrected_terms: list[str] = []

        for w in words:
            if w in self.index.postings:
                corrections.append(
                    {
                        "original": w,
                        "corrected": w,
                        "status": "Exact Match",
                        "edit_distance": 0,
                        "kgram_jaccard": 1.0,
                        "alternatives": [w],
                    }
                )
                corrected_terms.append(w)
                continue

            # Candidate pruning via K-gram index, fallback to full vocab if sparse
            k_cands = self.kgram.spelling_candidates(w, min_jaccard=0.12)
            jaccard_map = dict(k_cands)
            pool = [t for t, _ in k_cands] or self.vocab

            scored: list[tuple[int, float, int, str]] = []
            for term in pool:
                if abs(len(term) - len(w)) > max_dist + 1:
                    continue
                dist = levenshtein_distance(w, term)
                if dist <= max_dist:
                    scored.append((dist, -jaccard_map.get(term, 0.0), -self.term_corpus_freq.get(term, 0), term))

            scored.sort()
            if scored:
                best = scored[0]
                corrected_terms.append(best[3])
                corrections.append(
                    {
                        "original": w,
                        "corrected": best[3],
                        "status": "Corrected",
                        "edit_distance": best[0],
                        "kgram_jaccard": round(-best[1], 3),
                        "alternatives": [s[3] for s in scored[:5]],
                    }
                )
            else:
                corrected_terms.append(w)
                corrections.append(
                    {
                        "original": w,
                        "corrected": w,
                        "status": "Unresolved",
                        "edit_distance": -1,
                        "kgram_jaccard": 0.0,
                        "alternatives": [],
                    }
                )

        # Retrieve docs matching ALL corrected terms that exist in index (AND, fallback OR)
        posting_sets = [set(self.index.postings[t]) for t in corrected_terms if t in self.index.postings]
        if posting_sets:
            and_docs = set.intersection(*posting_sets)
            doc_ids = sorted(and_docs) if and_docs else sorted(set.union(*posting_sets))
            match_mode = "AND" if and_docs else "OR fallback"
        else:
            doc_ids = []
            match_mode = "None"

        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        return {
            "original_query": query,
            "corrected_query": " ".join(corrected_terms),
            "word_corrections": corrections,
            "doc_ids": doc_ids,
            "match_mode": match_mode,
            "time_us": round(elapsed_us, 2),
        }

    def resolve_phonetic(self, word: str) -> dict:
        t0 = time.perf_counter_ns()
        q = word.lower().strip()
        code, matches = self.soundex.lookup(q)
        # Rank Soundex matches by edit distance to input
        ranked = sorted(matches, key=lambda t: (levenshtein_distance(q, t), -self.term_corpus_freq.get(t, 0), t))
        docs: set[int] = set()
        for t in ranked:
            docs.update(self.index.postings.get(t, ()))
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        return {
            "query": q,
            "soundex_code": code,
            "matched_terms": ranked,
            "best_term": ranked[0] if ranked else None,
            "doc_ids": sorted(docs),
            "time_us": round(elapsed_us, 2),
        }


DEFAULT_TOLERANT_EXPERIMENTS: list[tuple[str, str]] = [
    ("retriev*", "Wildcard (Prefix)"),
    ("*indexing", "Wildcard (Suffix)"),
    ("comp*ter", "Wildcard (Infix)"),
    ("algorthm", "Edit Distance / Spelling"),
    ("retreval", "Edit Distance / Spelling"),
    ("databse serch", "Multi-Word Spelling Correction"),
    ("algorythmic", "Phonetic (Soundex)"),
    ("securitee", "Phonetic (Soundex)"),
    ("retrievel", "Phonetic (Soundex)"),
]


def _make_typo(word: str, vocab_set: set[str]) -> str:
    """Create a realistic OOV typo (edit distance 1-2) for a corpus word."""
    if len(word) >= 5:
        # Delete a middle character
        cand = word[: len(word) // 2] + word[len(word) // 2 + 1 :]
        if cand not in vocab_set:
            return cand
        # Transpose two middle characters
        i = len(word) // 2 - 1
        cand2 = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
        if cand2 not in vocab_set:
            return cand2
    return word[:-1] + "x" if len(word) > 3 else word + "z"


def _make_phonetic_variant(word: str, vocab_set: set[str]) -> str:
    """Create a phonetic misspelling preserving Soundex code."""
    target_code = soundex_code(word)
    vowels = "aeiou"
    for idx in range(1, len(word) - 1):
        if word[idx] in vowels:
            for alt_v in vowels:
                if alt_v != word[idx]:
                    cand = word[:idx] + alt_v + word[idx + 1 :]
                    if cand not in vocab_set and soundex_code(cand) == target_code:
                        return cand
    return word + "e"


def build_tolerant_queries(engine: TolerantRetrievalEngine) -> list[tuple[str, str]]:
    """Return 9 imperfect test queries adapted to the active uploaded corpus."""
    core_ir_words = {"algorithm", "retrieval", "computer", "indexing", "database", "search", "security"}
    vocab_set = set(engine.vocab)
    if len(core_ir_words & vocab_set) >= 5:
        return list(DEFAULT_TOLERANT_EXPERIMENTS)

    # Pick top frequent alpha words of length >= 6 from uploaded corpus
    candidates = [
        w
        for w, _ in sorted(engine.term_corpus_freq.items(), key=lambda kv: (-kv[1], kv[0]))
        if w.isalpha() and len(w) >= 6
    ]
    if len(candidates) < 3:
        candidates = [w for w in engine.vocab if w.isalpha() and len(w) >= 4]
    if not candidates:
        return list(DEFAULT_TOLERANT_EXPERIMENTS)

    w1 = candidates[0]
    w2 = candidates[min(1, len(candidates) - 1)]
    w3 = candidates[min(2, len(candidates) - 1)]
    w4 = candidates[min(3, len(candidates) - 1)]
    w5 = candidates[min(4, len(candidates) - 1)]

    t1 = _make_typo(w1, vocab_set)
    t2 = _make_typo(w2, vocab_set)
    t3 = _make_typo(w3, vocab_set)
    p1 = _make_phonetic_variant(w1, vocab_set)
    p2 = _make_phonetic_variant(w4, vocab_set)
    p3 = _make_phonetic_variant(w5, vocab_set)

    return [
        (f"{w1[:4]}*", "Wildcard (Prefix)"),
        (f"*{w2[-4:]}", "Wildcard (Suffix)"),
        (f"{w3[:2]}*{w3[-2:]}", "Wildcard (Infix)"),
        (t1, "Edit Distance / Spelling"),
        (t2, "Edit Distance / Spelling"),
        (f"{t1} {t3}", "Multi-Word Spelling Correction"),
        (p1, "Phonetic (Soundex)"),
        (p2, "Phonetic (Soundex)"),
        (p3, "Phonetic (Soundex)"),
    ]


def run_tolerant_experiments(engine: TolerantRetrievalEngine) -> list[dict]:
    """Run all imperfect query experiments across Wildcard, K-gram, Edit Distance, Spelling, Phonetic."""
    queries = build_tolerant_queries(engine)
    rows: list[dict] = []
    for query, category in queries:
        if "*" in query:
            kg_res = engine.resolve_wildcard(query, method="kgram")
            pm_res = engine.resolve_wildcard(query, method="permuterm")
            rows.append(
                {
                    "Imperfect Query": query,
                    "Technique": f"{category} (K-Gram & Permuterm)",
                    "Resolved Terms": ", ".join(kg_res["matched_terms"][:6]) or "—",
                    "Exact / Corrected": ", ".join(pm_res["matched_terms"][:3]) or "—",
                    "Docs Retrieved": len(kg_res["doc_ids"]),
                    "Latency (µs)": kg_res["time_us"],
                }
            )
        elif "Phonetic" in category:
            ph_res = engine.resolve_phonetic(query)
            rows.append(
                {
                    "Imperfect Query": query,
                    "Technique": f"Soundex ({ph_res['soundex_code']})",
                    "Resolved Terms": ", ".join(ph_res["matched_terms"][:6]) or "—",
                    "Exact / Corrected": ph_res["best_term"] or "—",
                    "Docs Retrieved": len(ph_res["doc_ids"]),
                    "Latency (µs)": ph_res["time_us"],
                }
            )
        else:
            sp_res = engine.resolve_spelling(query, max_dist=2)
            alts = [c["alternatives"][0] if c["alternatives"] else c["corrected"] for c in sp_res["word_corrections"]]
            rows.append(
                {
                    "Imperfect Query": query,
                    "Technique": "K-Gram + Edit Distance Spelling",
                    "Resolved Terms": ", ".join(alts),
                    "Exact / Corrected": sp_res["corrected_query"],
                    "Docs Retrieved": len(sp_res["doc_ids"]),
                    "Latency (µs)": sp_res["time_us"],
                }
            )
    return rows
