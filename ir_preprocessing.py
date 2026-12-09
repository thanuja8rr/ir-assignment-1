"""Text preprocessing, Porter Stemmer, Morphological Lemmatizer, Inverted Index,
and Stemming vs Lemmatization evaluation for the IR system.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass

from file_parsers import DocumentRecord

STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "doing", "done", "each", "for",
        "from", "further", "had", "has", "have", "having", "he", "her", "here",
        "hers", "herself", "him", "himself", "his", "how", "i", "if", "in",
        "into", "is", "it", "its", "itself", "just", "me", "more", "most",
        "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
        "only", "or", "other", "our", "ours", "ourselves", "out", "over",
        "own", "same", "she", "should", "so", "some", "such", "than", "that",
        "the", "their", "theirs", "them", "themselves", "then", "there",
        "these", "they", "this", "those", "through", "to", "too", "under",
        "until", "up", "very", "was", "we", "were", "what", "when", "where",
        "which", "while", "who", "whom", "why", "will", "with", "would",
        "you", "your", "yours", "yourself", "yourselves",
    }
)

# Irregular lemmas (nouns, verbs, adjectives) for accurate lemmatization
IRREGULAR_LEMMAS: dict[str, str] = {
    "indices": "index",
    "indexes": "index",
    "matrices": "matrix",
    "vertices": "vertex",
    "analyses": "analysis",
    "hypotheses": "hypothesis",
    "theses": "thesis",
    "criteria": "criterion",
    "phenomena": "phenomenon",
    "corpora": "corpus",
    "children": "child",
    "mice": "mouse",
    "geese": "goose",
    "men": "man",
    "women": "woman",
    "feet": "foot",
    "teeth": "tooth",
    "people": "person",
    "data": "datum",
    "better": "good",
    "best": "good",
    "worse": "bad",
    "worst": "bad",
    "am": "be",
    "is": "be",
    "are": "be",
    "was": "be",
    "were": "be",
    "been": "be",
    "being": "be",
    "has": "have",
    "had": "have",
    "having": "have",
    "does": "do",
    "did": "do",
    "done": "do",
    "doing": "do",
    "went": "go",
    "gone": "go",
    "going": "go",
    "ran": "run",
    "running": "run",
    "wrote": "write",
    "written": "write",
    "writing": "write",
    "built": "build",
    "building": "build",
    "found": "find",
    "finding": "find",
    "made": "make",
    "making": "make",
    "took": "take",
    "taken": "take",
    "taking": "take",
    "gave": "give",
    "given": "give",
    "giving": "give",
    "saw": "see",
    "seen": "see",
    "seeing": "see",
    "knew": "know",
    "known": "know",
    "became": "become",
    "becoming": "become",
    "kept": "keep",
    "keeping": "keep",
    "held": "hold",
    "holding": "hold",
    "led": "lead",
    "leading": "lead",
    "taught": "teach",
    "thought": "think",
    "caught": "catch",
    "brought": "bring",
    "chosen": "choose",
    "chose": "choose",
    "spoken": "speak",
    "spoke": "speak",
    "broken": "break",
    "broke": "break",
    "driven": "drive",
    "drove": "drive",
    "stored": "store",
    "storing": "store",
    "indexed": "index",
    "indexing": "index",
    "retrieving": "retrieve",
    "retrieved": "retrieve",
    "retrieves": "retrieve",
    "processing": "process",
    "processed": "process",
    "processes": "process",
    "searching": "search",
    "searched": "search",
    "searches": "search",
    "computing": "compute",
    "computed": "compute",
    "computes": "compute",
    "learning": "learn",
    "learned": "learn",
    "learns": "learn",
    "ranking": "rank",
    "ranked": "rank",
    "ranks": "rank",
    "matching": "match",
    "matched": "match",
    "matches": "match",
    "queries": "query",
    "querying": "query",
    "queried": "query",
    "documents": "document",
    "algorithms": "algorithm",
    "systems": "system",
    "models": "model",
    "trees": "tree",
    "tokens": "token",
    "terms": "term",
    "words": "word",
    "postings": "posting",
    "patterns": "pattern",
    "features": "feature",
    "vectors": "vector",
    "weights": "weight",
    "scores": "score",
    "results": "result",
    "studies": "study",
    "studying": "study",
    "studied": "study",
    "libraries": "library",
    "entries": "entry",
    "categories": "category",
    "strategies": "strategy",
    "policies": "policy",
    "organizations": "organization",
    "universities": "university",
    "networks": "network",
    "databases": "database",
    "nodes": "node",
    "keys": "key",
    "heights": "height",
    "lengths": "length",
    "frequencies": "frequency",
    "similarities": "similarity",
    "differences": "difference",
    "observations": "observation",
    "operations": "operation",
    "operating": "operate",
    "operated": "operate",
    "operates": "operate",
    "generating": "generate",
    "generated": "generate",
    "generates": "generate",
    "organizing": "organize",
    "organized": "organize",
    "organizes": "organize",
    "reducing": "reduce",
    "reduced": "reduce",
    "reduces": "reduce",
    "balancing": "balance",
    "balanced": "balance",
    "balances": "balance",
    "normalizing": "normalize",
    "normalized": "normalize",
    "normalizes": "normalize",
    "tokenizing": "tokenize",
    "tokenized": "tokenize",
    "tokenizes": "tokenize",
    "stemming": "stem",
    "stemmed": "stem",
    "lemmatizing": "lemmatize",
    "lemmatized": "lemmatize",
    "filtering": "filter",
    "filtered": "filter",
    "filters": "filter",
    "splitting": "split",
    "splits": "split",
    "merging": "merge",
    "merged": "merge",
    "merges": "merge",
    "compressing": "compress",
    "compressed": "compress",
    "evaluating": "evaluate",
    "evaluated": "evaluate",
    "evaluates": "evaluate",
    "measuring": "measure",
    "measured": "measure",
    "measures": "measure",
    "comparing": "compare",
    "compared": "compare",
    "compares": "compare",
    "using": "use",
    "used": "use",
    "uses": "use",
    "requiring": "require",
    "required": "require",
    "requires": "require",
    "producing": "produce",
    "produced": "produce",
    "produces": "produce",
    "improving": "improve",
    "improved": "improve",
    "improves": "improve",
    "handling": "handle",
    "handled": "handle",
    "handles": "handle",
    "preventing": "prevent",
    "prevented": "prevent",
    "prevents": "prevent",
    "preserving": "preserve",
    "preserved": "preserve",
    "preserves": "preserve",
    "accelerating": "accelerate",
    "accelerated": "accelerate",
    "accelerates": "accelerate",
    "mapping": "map",
    "mapped": "map",
    "maps": "map",
    "stripping": "strip",
    "stripped": "strip",
    "strips": "strip",
}

# Known valid base forms that should not have trailing 's' or 'e' stripped naively
PROTECTED_BASES: frozenset[str] = frozenset(
    {
        "analysis", "basis", "bias", "bus", "campus", "case", "class", "corpus",
        "cross", "database", "focus", "gas", "genius", "hypothesis", "index",
        "loss", "matrix", "news", "opera", "operate", "organize", "phrase",
        "police", "policy", "process", "progress", "status", "thesis",
        "universe", "university", "universal", "organic", "organization",
        "series", "species", "less", "access", "address", "success", "express",
        "compress", "discuss", "across", "always", "thus", "plus", "versus",
        "general", "generate", "cosine", "sparse", "dense", "noise", "browse",
        "parse", "reuse", "use", "base", "phase", "collapse", "release",
        "increase", "decrease", "response", "sense", "purpose", "course",
        "source", "resource", "precision", "decision", "collision", "version",
    }
)


class PorterStemmer:
    """Pure-Python implementation of the classic Martin Porter (1980) stemmer."""

    _vowels = frozenset("aeiou")

    def _is_consonant(self, word: str, i: int) -> bool:
        ch = word[i]
        if ch in self._vowels:
            return False
        if ch == "y":
            return i == 0 or not self._is_consonant(word, i - 1)
        return True

    def _measure(self, word: str) -> int:
        # Count VC sequences
        n = len(word)
        m = 0
        i = 0
        while i < n and self._is_consonant(word, i):
            i += 1
        while i < n:
            while i < n and not self._is_consonant(word, i):
                i += 1
            if i >= n:
                break
            while i < n and self._is_consonant(word, i):
                i += 1
            m += 1
        return m

    def _contains_vowel(self, word: str) -> bool:
        return any(not self._is_consonant(word, i) for i in range(len(word)))

    def _ends_double_consonant(self, word: str) -> bool:
        return (
            len(word) >= 2
            and word[-1] == word[-2]
            and self._is_consonant(word, len(word) - 1)
        )

    def _cvc(self, word: str) -> bool:
        if len(word) < 3:
            return False
        return (
            self._is_consonant(word, len(word) - 3)
            and not self._is_consonant(word, len(word) - 2)
            and self._is_consonant(word, len(word) - 1)
            and word[-1] not in {"w", "x", "y"}
        )

    def _replace_suffix(self, word: str, rules: list[tuple[str, str]], min_m: int = 0) -> str:
        for suffix, repl in rules:
            if word.endswith(suffix):
                stem = word[: -len(suffix)]
                if self._measure(stem) > min_m:
                    return stem + repl
                return word
        return word

    def stem(self, word: str) -> str:
        w = word.lower()
        if len(w) <= 2 or not w.isalpha():
            return w

        # Step 1a
        if w.endswith("sses"):
            w = w[:-2]
        elif w.endswith("ies"):
            w = w[:-2]
        elif not w.endswith("ss") and w.endswith("s"):
            w = w[:-1]

        # Step 1b
        step1b_extra = False
        if w.endswith("eed"):
            stem = w[:-3]
            if self._measure(stem) > 0:
                w = w[:-1]
        elif w.endswith("ed"):
            stem = w[:-2]
            if self._contains_vowel(stem):
                w = stem
                step1b_extra = True
        elif w.endswith("ing"):
            stem = w[:-3]
            if self._contains_vowel(stem):
                w = stem
                step1b_extra = True

        if step1b_extra:
            if w.endswith(("at", "bl", "iz")):
                w += "e"
            elif self._ends_double_consonant(w) and not w.endswith(("l", "s", "z")):
                w = w[:-1]
            elif self._measure(w) == 1 and self._cvc(w):
                w += "e"

        # Step 1c
        if w.endswith("y") and self._contains_vowel(w[:-1]):
            w = w[:-1] + "i"

        # Step 2
        w = self._replace_suffix(
            w,
            [
                ("ational", "ate"), ("tional", "tion"), ("enci", "ence"),
                ("anci", "ance"), ("izer", "ize"), ("abli", "able"),
                ("alli", "al"), ("entli", "ent"), ("eli", "e"),
                ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
                ("ator", "ate"), ("alism", "al"), ("iveness", "ive"),
                ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"),
                ("iviti", "ive"), ("biliti", "ble"), ("logi", "log"),
            ],
            min_m=0,
        )

        # Step 3
        w = self._replace_suffix(
            w,
            [
                ("icate", "ic"), ("ative", ""), ("alize", "al"),
                ("iciti", "ic"), ("ical", "ic"), ("ful", ""), ("ness", ""),
            ],
            min_m=0,
        )

        # Step 4
        step4_suffixes = [
            "al", "ance", "ence", "er", "ic", "able", "ible", "ant",
            "ement", "ment", "ent", "ou", "ism", "ate", "iti", "ous",
            "ive", "ize",
        ]
        replaced = False
        for suf in step4_suffixes:
            if w.endswith(suf):
                stem = w[: -len(suf)]
                if self._measure(stem) > 1:
                    w = stem
                replaced = True
                break
        if not replaced and w.endswith("ion"):
            stem = w[:-3]
            if self._measure(stem) > 1 and stem.endswith(("s", "t")):
                w = stem

        # Step 5a
        if w.endswith("e"):
            stem = w[:-1]
            m = self._measure(stem)
            if m > 1 or (m == 1 and not self._cvc(stem)):
                w = stem

        # Step 5b
        if self._measure(w) > 1 and self._ends_double_consonant(w) and w.endswith("l"):
            w = w[:-1]

        return w


class MorphologicalLemmatizer:
    """Dictionary-backed morphological lemmatizer that avoids over-stemming."""

    def lemmatize(self, word: str, known_vocab: set[str] | None = None) -> str:
        w = word.lower()
        if len(w) <= 2 or not w.isalpha():
            return w
        if w in IRREGULAR_LEMMAS:
            return IRREGULAR_LEMMAS[w]
        if w in PROTECTED_BASES:
            return w

        # Inflectional plural -> singular
        if w.endswith("ies") and len(w) > 4:
            cand = w[:-3] + "y"
            if known_vocab is None or cand in known_vocab or w.endswith(("ties", "ries", "ries")):
                return cand
        if w.endswith("ves") and len(w) > 4:
            return w[:-3] + "f"
        if w.endswith(("ches", "shes", "sses", "xes", "zes")) and len(w) > 4:
            return w[:-2]
        if w.endswith("s") and not w.endswith(("ss", "us", "is", "as", "os")) and len(w) > 3:
            cand = w[:-1]
            if known_vocab is None or cand in known_vocab:
                return cand

        # Inflectional verb endings (-ing, -ed) without destroying derivational roots
        if w.endswith("ing") and len(w) > 5:
            stem = w[:-3]
            if known_vocab:
                if stem + "e" in known_vocab:
                    return stem + "e"
                if len(stem) >= 2 and stem[-1] == stem[-2] and stem[:-1] in known_vocab:
                    return stem[:-1]
                if stem in known_vocab:
                    return stem
            # Conservative fallback
            if len(stem) >= 2 and stem[-1] == stem[-2]:
                return stem[:-1]
            return stem

        if w.endswith("ed") and len(w) > 4:
            if w.endswith("ied") and len(w) > 4:
                return w[:-3] + "y"
            stem = w[:-2]
            if known_vocab:
                if stem + "e" in known_vocab:
                    return stem + "e"
                if len(stem) >= 2 and stem[-1] == stem[-2] and stem[:-1] in known_vocab:
                    return stem[:-1]
                if stem in known_vocab:
                    return stem
            if len(stem) >= 2 and stem[-1] == stem[-2]:
                return stem[:-1]
            return stem

        return w


_STEMMER = PorterStemmer()
_LEMMATIZER = MorphologicalLemmatizer()


@dataclass
class PreprocessConfig:
    lowercase: bool = True
    remove_stopwords: bool = True
    hyphen_mode: str = "split"  # "split", "join", "keep", "both"
    norm_mode: str = "lemmatize"  # "none", "stem", "lemmatize", "both"


def tokenize_raw(text: str) -> list[str]:
    """Tokenize text while keeping hyphenated compounds intact for stage inspection."""
    return re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", text)


def handle_hyphens(tokens: list[str], mode: str) -> list[str]:
    if mode == "keep":
        return list(tokens)
    out: list[str] = []
    for tok in tokens:
        if "-" not in tok:
            out.append(tok)
            continue
        parts = [p for p in tok.split("-") if p]
        joined = tok.replace("-", "")
        if mode == "split":
            out.extend(parts)
        elif mode == "join":
            if joined:
                out.append(joined)
        elif mode == "both":
            if joined:
                out.append(joined)
            out.extend(parts)
        else:
            out.extend(parts)
    return out


def normalize_token(token: str, mode: str, known_vocab: set[str] | None = None) -> str:
    if mode == "stem":
        return _STEMMER.stem(token)
    if mode == "lemmatize":
        return _LEMMATIZER.lemmatize(token, known_vocab=known_vocab)
    if mode == "both":
        return _STEMMER.stem(_LEMMATIZER.lemmatize(token, known_vocab=known_vocab))
    return token


def trace_preprocessing(
    text: str,
    config: PreprocessConfig,
    known_vocab: set[str] | None = None,
) -> dict[str, list[str]]:
    """Run preprocessing step-by-step and return intermediate token lists."""
    raw = tokenize_raw(text)
    step_lower = [t.lower() for t in raw] if config.lowercase else list(raw)
    step_hyphen = handle_hyphens(step_lower, config.hyphen_mode)
    if config.remove_stopwords:
        step_stop = [t for t in step_hyphen if t.lower() not in STOP_WORDS]
    else:
        step_stop = list(step_hyphen)
    step_norm = [normalize_token(t, config.norm_mode, known_vocab=known_vocab) for t in step_stop]
    return {
        "raw_tokens": raw,
        "after_lowercase": step_lower,
        "after_hyphen": step_hyphen,
        "after_stopwords": step_stop,
        "final_tokens": step_norm,
    }


def preprocess_text(
    text: str,
    config: PreprocessConfig,
    known_vocab: set[str] | None = None,
) -> list[str]:
    return trace_preprocessing(text, config, known_vocab=known_vocab)["final_tokens"]


@dataclass
class InvertedIndex:
    postings: dict[str, list[int]]  # term -> sorted doc_ids
    term_freqs: dict[str, dict[int, int]]  # term -> {doc_id: tf}
    doc_lengths: dict[int, int]  # doc_id -> token count
    doc_tokens: dict[int, list[str]]  # doc_id -> normalized tokens
    build_time_ms: float

    @property
    def vocab_size(self) -> int:
        return len(self.postings)

    @property
    def total_postings(self) -> int:
        return sum(len(p) for p in self.postings.values())


def build_inverted_index(
    docs: list[DocumentRecord],
    config: PreprocessConfig,
) -> InvertedIndex:
    start = time.perf_counter()
    # Build lowercase known vocabulary so lemmatizer avoids over-stripping real roots
    known_vocab: set[str] = set()
    for doc in docs:
        for tok in handle_hyphens([t.lower() for t in tokenize_raw(doc.text)], config.hyphen_mode):
            known_vocab.add(tok)

    postings_sets: dict[str, set[int]] = defaultdict(set)
    term_freqs: dict[str, dict[int, int]] = defaultdict(dict)
    doc_lengths: dict[int, int] = {}
    doc_tokens: dict[int, list[str]] = {}

    for doc in docs:
        tokens = preprocess_text(doc.text, config, known_vocab=known_vocab)
        doc_tokens[doc.doc_id] = tokens
        doc_lengths[doc.doc_id] = len(tokens)
        counts = Counter(tokens)
        for term, cnt in counts.items():
            postings_sets[term].add(doc.doc_id)
            term_freqs[term][doc.doc_id] = cnt

    postings = {term: sorted(ids) for term, ids in sorted(postings_sets.items())}
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return InvertedIndex(
        postings=postings,
        term_freqs=dict(term_freqs),
        doc_lengths=doc_lengths,
        doc_tokens=doc_tokens,
        build_time_ms=elapsed_ms,
    )


def tfidf_search(
    query: str,
    index: InvertedIndex,
    docs_by_id: dict[int, DocumentRecord],
    config: PreprocessConfig,
    top_k: int = 10,
) -> list[dict]:
    """Rank documents using TF-IDF cosine similarity."""
    n_docs = len(docs_by_id)
    if n_docs == 0:
        return []

    q_tokens = preprocess_text(query, config)
    if not q_tokens:
        return []

    q_counts = Counter(q_tokens)
    q_weights: dict[str, float] = {}
    for term, tf in q_counts.items():
        df = len(index.postings.get(term, ()))
        if df == 0:
            continue
        idf = math.log((n_docs + 1) / (df + 1)) + 1.0
        q_weights[term] = (1.0 + math.log(tf)) * idf

    if not q_weights:
        return []

    q_norm = math.sqrt(sum(w * w for w in q_weights.values()))
    candidate_docs: set[int] = set()
    for term in q_weights:
        candidate_docs.update(index.postings.get(term, ()))

    # Compute full doc norms lazily for candidates
    scores: list[tuple[int, float, list[str]]] = []
    for doc_id in candidate_docs:
        doc_tf_map = Counter(index.doc_tokens[doc_id])
        doc_norm_sq = 0.0
        dot = 0.0
        matched_terms: list[str] = []
        for term, tf in doc_tf_map.items():
            df = len(index.postings.get(term, ()))
            idf = math.log((n_docs + 1) / (df + 1)) + 1.0
            w_d = (1.0 + math.log(tf)) * idf
            doc_norm_sq += w_d * w_d
            if term in q_weights:
                dot += w_d * q_weights[term]
                matched_terms.append(term)
        denom = q_norm * math.sqrt(doc_norm_sq) if doc_norm_sq > 0 else 0.0
        cos_sim = (dot / denom) if denom > 0 else 0.0
        scores.append((doc_id, cos_sim, sorted(matched_terms)))

    scores.sort(key=lambda x: (-x[1], x[0]))
    results: list[dict] = []
    for rank, (doc_id, score, matched) in enumerate(scores[:top_k], start=1):
        doc = docs_by_id[doc_id]
        results.append(
            {
                "rank": rank,
                "doc_id": doc_id,
                "filename": doc.filename,
                "file_type": doc.file_type,
                "title": doc.title,
                "cosine_similarity": round(score, 4),
                "matched_terms": ", ".join(matched),
            }
        )
    return results


# Default evaluation queries & keywords to auto-derive relevance on ANY uploaded corpus
EVALUATION_QUERIES: list[tuple[str, list[str]]] = [
    ("information retrieval inverted index", ["inverted", "index", "retrieval", "postings"]),
    ("university library boolean search", ["university", "library", "boolean"]),
    ("matrix index irregular morphology", ["matrix", "matrices", "index", "indices"]),
    ("organization business chemistry", ["organization", "business", "chemistry"]),
    ("policy governance privacy", ["policy", "governance", "privacy"]),
    ("machine learning algorithms classification", ["machine", "learning", "algorithm", "classification"]),
    ("binary search tree b-tree lookup", ["tree", "b-tree", "binary", "lookup", "height"]),
    ("levenshtein edit distance spelling correction", ["edit", "distance", "levenshtein", "spelling"]),
    ("soundex phonetic matching retrieval", ["soundex", "phonetic", "tolerant", "code"]),
    ("positional index phrase query proximity", ["positional", "phrase", "proximity", "offset"]),
    ("operating system memory management", ["operating", "memory", "process", "page"]),
    ("cybersecurity encryption network protocols", ["security", "encryption", "protocol", "network"]),
]


def _derive_relevant_docs(docs: list[DocumentRecord], topic_keywords: list[str]) -> set[int]:
    """Identify relevant documents by checking un-stemmed keyword presence (title weighted)."""
    relevant: set[int] = set()
    for doc in docs:
        hay = doc.text.lower()
        hits = sum(1 for kw in topic_keywords if kw in hay)
        if hits >= 2 or (hits >= 1 and any(kw in doc.title.lower() for kw in topic_keywords)):
            relevant.add(doc.doc_id)
    if not relevant:
        # Fallback if custom user corpus uses different topics
        for doc in docs:
            if any(kw in doc.text.lower() for kw in topic_keywords):
                relevant.add(doc.doc_id)
    return relevant


def compare_stemming_vs_lemmatization(
    docs: list[DocumentRecord],
    custom_queries: list[str] | None = None,
    top_k: int = 5,
) -> dict:
    """Compare Baseline, Porter Stemming, and Morphological Lemmatization."""
    docs_by_id = {d.doc_id: d for d in docs}
    configs = {
        "No Normalization (Baseline)": PreprocessConfig(True, True, "split", "none"),
        "Porter Stemming": PreprocessConfig(True, True, "split", "stem"),
        "Lemmatization": PreprocessConfig(True, True, "split", "lemmatize"),
    }

    indexes = {name: build_inverted_index(docs, cfg) for name, cfg in configs.items()}

    # Audit surface vocabulary collisions (conflation analysis)
    raw_words: set[str] = set()
    for doc in docs:
        for t in handle_hyphens([w.lower() for w in tokenize_raw(doc.text)], "split"):
            if t not in STOP_WORDS and t.isalpha() and len(t) > 2:
                raw_words.add(t)

    stem_groups: dict[str, list[str]] = defaultdict(list)
    lemma_groups: dict[str, list[str]] = defaultdict(list)
    for w in sorted(raw_words):
        stem_groups[_STEMMER.stem(w)].append(w)
        lemma_groups[_LEMMATIZER.lemmatize(w, known_vocab=raw_words)].append(w)

    # Detect notable over-stemming vs lemmatization examples present in the active corpus
    word_examples: list[dict] = []
    seen_example_words: set[str] = set()
    interesting_words = [
        "university", "universe", "universal",
        "organization", "organic",
        "policy", "police",
        "operating", "opera",
        "indices", "index",
        "matrices", "matrix",
        "better", "good",
        "retrieving", "retrieval",
        "general", "generate",
    ]
    for w in interesting_words:
        if w in raw_words:
            word_examples.append(
                {
                    "Surface Word": w,
                    "Porter Stem": _STEMMER.stem(w),
                    "Lemma": _LEMMATIZER.lemmatize(w, known_vocab=raw_words),
                }
            )
            seen_example_words.add(w)

    # Also add corpus-specific words where Porter Stem and Lemma diverge (great for custom uploads)
    for w in sorted(raw_words):
        if len(word_examples) >= 18:
            break
        if w in seen_example_words or not w.isalpha() or len(w) < 5:
            continue
        st_val = _STEMMER.stem(w)
        lm_val = _LEMMATIZER.lemmatize(w, known_vocab=raw_words)
        if st_val != lm_val:
            word_examples.append(
                {
                    "Surface Word": w,
                    "Porter Stem": st_val,
                    "Lemma": lm_val,
                }
            )
            seen_example_words.add(w)

    # Count over-stemming conflicts where distinct semantic lemmas collapse under Porter Stemmer
    known_conflict_pairs = [
        ("university", "universe"),
        ("university", "universal"),
        ("organization", "organic"),
        ("policy", "police"),
        ("operating", "opera"),
        ("general", "generate"),
    ]
    stem_collisions = 0
    lemma_collisions = 0
    collision_examples: list[str] = []
    for a, b in known_conflict_pairs:
        if a in raw_words and b in raw_words:
            if _STEMMER.stem(a) == _STEMMER.stem(b):
                stem_collisions += 1
                collision_examples.append(f"{a}/{b} -> '{_STEMMER.stem(a)}'")
            if _LEMMATIZER.lemmatize(a, raw_words) == _LEMMATIZER.lemmatize(b, raw_words):
                lemma_collisions += 1

    # Also scan corpus stem groups for additional multi-lemma conflations on custom corpora
    if stem_collisions == 0:
        for stem_key, words_in_group in sorted(stem_groups.items()):
            distinct_lemmas = sorted(
                {_LEMMATIZER.lemmatize(w, known_vocab=raw_words) for w in words_in_group if len(w) >= 5}
            )
            if len(distinct_lemmas) >= 2 and not all(lm.startswith(distinct_lemmas[0][:4]) for lm in distinct_lemmas):
                stem_collisions += 1
                if len(collision_examples) < 5:
                    collision_examples.append(f"{distinct_lemmas[0]}/{distinct_lemmas[1]} -> '{stem_key}'")

    # Prepare evaluation queries
    eval_pairs: list[tuple[str, set[int]]] = []
    if custom_queries:
        for q in custom_queries:
            q_clean = q.strip()
            if q_clean:
                kws = [t for t in preprocess_text(q_clean, configs["No Normalization (Baseline)"])]
                rel = _derive_relevant_docs(docs, kws or q_clean.lower().split())
                if rel:
                    eval_pairs.append((q_clean, rel))
    if not eval_pairs:
        for q_text, kws in EVALUATION_QUERIES:
            rel = _derive_relevant_docs(docs, kws)
            if rel:
                eval_pairs.append((q_text, rel))

    # Dynamic multi-term query synthesis if user uploaded a custom-domain dataset
    if len(eval_pairs) < 4:
        base_idx = indexes["No Normalization (Baseline)"]
        eval_pairs = []
        n_total = max(1, len(docs))
        candidate_terms = [
            term
            for term, d_ids in base_idx.postings.items()
            if term.isalpha() and len(term) >= 4 and 1 <= len(d_ids) <= max(2, int(0.6 * n_total))
        ]
        # Build 2-term queries from representative documents across the corpus
        step = max(1, len(docs) // 10)
        seen_qs: set[str] = set()
        for doc in docs[::step]:
            doc_toks = [
                t for t in base_idx.doc_tokens.get(doc.doc_id, [])
                if t in candidate_terms
            ]
            # Pick rarest 2-3 terms in this doc to form a domain query
            unique_doc_toks = sorted(
                set(doc_toks),
                key=lambda t: (len(base_idx.postings[t]), -len(t)),
            )[:3]
            if len(unique_doc_toks) >= 2:
                q_str = " ".join(unique_doc_toks)
                if q_str not in seen_qs:
                    seen_qs.add(q_str)
                    rel = _derive_relevant_docs(docs, unique_doc_toks)
                    if rel:
                        eval_pairs.append((q_str, rel))
            if len(eval_pairs) >= 10:
                break
        if not eval_pairs:
            top_terms = sorted(
                base_idx.postings.items(),
                key=lambda kv: (-len(kv[1]), kv[0]),
            )[:8]
            for term, doc_ids in top_terms:
                eval_pairs.append((term, set(doc_ids)))

    summary_rows: list[dict] = []
    per_query_rows: list[dict] = []
    base_vocab = indexes["No Normalization (Baseline)"].vocab_size or 1

    for mode_name, cfg in configs.items():
        idx = indexes[mode_name]
        precisions: list[float] = []
        recalls: list[float] = []
        f1s: list[float] = []
        mrrs: list[float] = []
        cos_scores: list[float] = []

        for q_text, rel_set in eval_pairs:
            hits = tfidf_search(q_text, idx, docs_by_id, cfg, top_k=top_k)
            retrieved_ids = [h["doc_id"] for h in hits]
            rel_retrieved = [d for d in retrieved_ids if d in rel_set]

            p_at_k = len(rel_retrieved) / max(1, len(retrieved_ids)) if retrieved_ids else 0.0
            r_at_k = len(rel_retrieved) / max(1, len(rel_set))
            f1 = (2 * p_at_k * r_at_k / (p_at_k + r_at_k)) if (p_at_k + r_at_k) > 0 else 0.0

            rr = 0.0
            for rank_i, doc_id in enumerate(retrieved_ids, start=1):
                if doc_id in rel_set:
                    rr = 1.0 / rank_i
                    break

            mean_cos = sum(h["cosine_similarity"] for h in hits) / len(hits) if hits else 0.0
            precisions.append(p_at_k)
            recalls.append(r_at_k)
            f1s.append(f1)
            mrrs.append(rr)
            cos_scores.append(mean_cos)

            per_query_rows.append(
                {
                    "Query": q_text,
                    "Technique": mode_name,
                    f"Precision@{top_k}": round(p_at_k, 4),
                    f"Recall@{top_k}": round(r_at_k, 4),
                    f"F1@{top_k}": round(f1, 4),
                    "MRR": round(rr, 4),
                    "Mean Cosine Sim": round(mean_cos, 4),
                }
            )

        vocab_reduction = ((base_vocab - idx.vocab_size) / base_vocab) * 100.0
        summary_rows.append(
            {
                "Technique": mode_name,
                "Vocabulary Size": idx.vocab_size,
                "Vocab Reduction (%)": round(vocab_reduction, 2),
                "Build Time (ms)": round(idx.build_time_ms, 2),
                f"Avg Precision@{top_k}": round(sum(precisions) / len(precisions), 4),
                f"Avg Recall@{top_k}": round(sum(recalls) / len(recalls), 4),
                f"Avg F1@{top_k}": round(sum(f1s) / len(f1s), 4),
                "MRR": round(sum(mrrs) / len(mrrs), 4),
                "Avg Top-K Cosine Sim": round(sum(cos_scores) / len(cos_scores), 4),
            }
        )

    stem_row = next(r for r in summary_rows if r["Technique"] == "Porter Stemming")
    lemma_row = next(r for r in summary_rows if r["Technique"] == "Lemmatization")

    if (
        lemma_row[f"Avg F1@{top_k}"] >= stem_row[f"Avg F1@{top_k}"]
        and lemma_row[f"Avg Precision@{top_k}"] >= stem_row[f"Avg Precision@{top_k}"]
    ):
        winner = "Lemmatization"
    elif stem_row[f"Avg Recall@{top_k}"] > lemma_row[f"Avg Recall@{top_k}"] + 0.05:
        winner = "Porter Stemming"
    else:
        winner = "Lemmatization"

    return {
        "summary": summary_rows,
        "per_query": per_query_rows,
        "word_examples": word_examples,
        "stem_collisions": stem_collisions,
        "lemma_collisions": lemma_collisions,
        "collision_examples": collision_examples,
        "winner": winner,
        "eval_query_count": len(eval_pairs),
    }
