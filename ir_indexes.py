"""Biword Index and Positional Index implementation for Phrase Query Processing."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass

from file_parsers import DocumentRecord
from ir_preprocessing import PreprocessConfig, preprocess_text


@dataclass
class BiwordIndex:
    """Maps consecutive 2-word pairs ('w1 w2') to sorted lists of document IDs."""

    postings: dict[str, list[int]]
    doc_tokens: dict[int, list[str]]
    build_time_ms: float

    @property
    def num_biwords(self) -> int:
        return len(self.postings)

    def search_phrase(self, query_tokens: list[str]) -> dict:
        t0 = time.perf_counter_ns()
        if len(query_tokens) == 0:
            return {"doc_ids": [], "biwords_used": [], "time_us": 0.0, "note": "Empty query."}
        if len(query_tokens) == 1:
            # Single word fallback: union of biwords containing token
            tok = query_tokens[0]
            matched = {
                doc_id
                for bw, docs in self.postings.items()
                if tok in bw.split()
                for doc_id in docs
            }
            elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
            return {
                "doc_ids": sorted(matched),
                "biwords_used": [f"*{tok}*"],
                "time_us": round(elapsed_us, 2),
                "note": "Single-term query; biword index is designed for >=2 word phrases.",
            }

        biwords = [f"{query_tokens[i]} {query_tokens[i + 1]}" for i in range(len(query_tokens) - 1)]
        lists = [self.postings.get(bw, []) for bw in biwords]
        if any(len(lst) == 0 for lst in lists):
            elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
            return {
                "doc_ids": [],
                "biwords_used": biwords,
                "time_us": round(elapsed_us, 2),
                "note": "At least one required biword is absent from the index.",
            }

        common = set(lists[0])
        for lst in lists[1:]:
            common &= set(lst)
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        return {
            "doc_ids": sorted(common),
            "biwords_used": biwords,
            "time_us": round(elapsed_us, 2),
            "note": (
                "Exact for 2-word phrases; approximates >=3-word phrases by intersecting overlapping biwords."
                if len(query_tokens) >= 3
                else "Exact 2-word biword match."
            ),
        }


@dataclass
class PositionalIndex:
    """Maps each term to {doc_id: [sorted integer token positions]}."""

    postings: dict[str, dict[int, list[int]]]
    doc_tokens: dict[int, list[str]]
    build_time_ms: float

    @property
    def vocab_size(self) -> int:
        return len(self.postings)

    @property
    def total_positions(self) -> int:
        return sum(len(pos_list) for doc_map in self.postings.values() for pos_list in doc_map.values())

    def search_phrase(self, query_tokens: list[str]) -> dict:
        t0 = time.perf_counter_ns()
        if not query_tokens:
            return {"doc_ids": [], "match_positions": {}, "time_us": 0.0}

        if len(query_tokens) == 1:
            doc_map = self.postings.get(query_tokens[0], {})
            elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
            return {
                "doc_ids": sorted(doc_map.keys()),
                "match_positions": {d: list(ps) for d, ps in doc_map.items()},
                "time_us": round(elapsed_us, 2),
            }

        term_maps = [self.postings.get(tok, {}) for tok in query_tokens]
        if any(not m for m in term_maps):
            elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
            return {"doc_ids": [], "match_positions": {}, "time_us": round(elapsed_us, 2)}

        candidate_docs = set(term_maps[0].keys())
        for m in term_maps[1:]:
            candidate_docs &= set(m.keys())

        match_positions: dict[int, list[int]] = {}
        for doc_id in sorted(candidate_docs):
            pos_sets = [set(m[doc_id]) for m in term_maps]
            starts = [
                p
                for p in term_maps[0][doc_id]
                if all((p + offset) in pos_sets[offset] for offset in range(1, len(query_tokens)))
            ]
            if starts:
                match_positions[doc_id] = starts

        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        return {
            "doc_ids": sorted(match_positions.keys()),
            "match_positions": match_positions,
            "time_us": round(elapsed_us, 2),
        }

    def search_proximity(self, term1: str, term2: str, max_distance: int) -> dict:
        """Find docs where term1 and term2 appear within max_distance tokens of each other."""
        t0 = time.perf_counter_ns()
        m1 = self.postings.get(term1, {})
        m2 = self.postings.get(term2, {})
        common = sorted(set(m1.keys()) & set(m2.keys()))
        matches: dict[int, list[tuple[int, int]]] = {}
        for doc_id in common:
            pairs: list[tuple[int, int]] = []
            for p1 in m1[doc_id]:
                for p2 in m2[doc_id]:
                    if 0 < abs(p1 - p2) <= max_distance:
                        pairs.append((p1, p2))
            if pairs:
                matches[doc_id] = pairs
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        return {
            "doc_ids": sorted(matches.keys()),
            "pairs": matches,
            "time_us": round(elapsed_us, 2),
        }


def build_phrase_indexes(
    docs: list[DocumentRecord],
    config: PreprocessConfig,
) -> tuple[BiwordIndex, PositionalIndex]:
    """Build both Biword Index and Positional Index on the same preprocessed token stream."""
    doc_tokens: dict[int, list[str]] = {}
    for doc in docs:
        doc_tokens[doc.doc_id] = preprocess_text(doc.text, config)

    # Biword Index
    t0 = time.perf_counter()
    biword_sets: dict[str, set[int]] = defaultdict(set)
    for doc_id, tokens in doc_tokens.items():
        for i in range(len(tokens) - 1):
            biword_sets[f"{tokens[i]} {tokens[i + 1]}"].add(doc_id)
    biword_postings = {bw: sorted(ids) for bw, ids in sorted(biword_sets.items())}
    biword_ms = (time.perf_counter() - t0) * 1000.0

    # Positional Index
    t1 = time.perf_counter()
    pos_map: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for doc_id, tokens in doc_tokens.items():
        for pos, term in enumerate(tokens):
            pos_map[term][doc_id].append(pos)
    pos_postings = {
        term: {d: ps for d, ps in sorted(d_map.items())}
        for term, d_map in sorted(pos_map.items())
    }
    pos_ms = (time.perf_counter() - t1) * 1000.0

    return (
        BiwordIndex(postings=biword_postings, doc_tokens=doc_tokens, build_time_ms=biword_ms),
        PositionalIndex(postings=pos_postings, doc_tokens=doc_tokens, build_time_ms=pos_ms),
    )


def extract_token_context(tokens: list[str], center_pos: int, window: int = 6) -> str:
    lo = max(0, center_pos - window)
    hi = min(len(tokens), center_pos + window + 1)
    prefix = "..." if lo > 0 else ""
    suffix = "..." if hi < len(tokens) else ""
    return f"{prefix}{' '.join(tokens[lo:hi])}{suffix}"


def find_biword_false_positives(
    docs_by_id: dict[int, DocumentRecord],
    biword_idx: BiwordIndex,
    pos_idx: PositionalIndex,
    config: PreprocessConfig,
    candidate_phrases: list[str] | None = None,
) -> list[dict]:
    """Detect phrases where Biword Index returns false-positive documents rejected by Positional Index."""
    phrases = list(
        candidate_phrases
        or [
            "machine learning algorithms",
            "information retrieval system",
            "natural language processing",
            "deep neural network",
            "distributed database system",
        ]
    )

    # Auto-mine 3-word candidate phrases from overlapping biwords in the active corpus
    # so uploaded custom datasets automatically surface any real Biword false positives
    by_first_word: dict[str, list[tuple[str, list[int]]]] = defaultdict(list)
    for bw, d_ids in biword_idx.postings.items():
        parts = bw.split()
        if len(parts) == 2 and len(d_ids) >= 2:
            by_first_word[parts[0]].append((parts[1], d_ids))

    mined: list[str] = []
    for bw, d_ids in sorted(biword_idx.postings.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(mined) >= 80:
            break
        parts = bw.split()
        if len(parts) != 2 or len(d_ids) < 2:
            continue
        w1, w2 = parts
        d_set = set(d_ids)
        for w3, next_ids in by_first_word.get(w2, []):
            if w3 != w1 and (d_set & set(next_ids)):
                mined.append(f"{w1} {w2} {w3}")
                if len(mined) >= 80:
                    break

    findings: list[dict] = []
    seen_norm: set[tuple[str, ...]] = set()

    for phrase in phrases + mined:
        q_tokens = preprocess_text(phrase, config)
        norm_key = tuple(q_tokens)
        if len(q_tokens) < 3 or norm_key in seen_norm:
            continue
        seen_norm.add(norm_key)
        bw_res = biword_idx.search_phrase(q_tokens)
        pos_res = pos_idx.search_phrase(q_tokens)
        fp_ids = sorted(set(bw_res["doc_ids"]) - set(pos_res["doc_ids"]))
        if fp_ids:
            fp_docs = [f"Doc {d} ({docs_by_id[d].filename})" for d in fp_ids]
            findings.append(
                {
                    "Phrase Query": phrase,
                    "Normalized Tokens": " ".join(q_tokens),
                    "Biwords Checked": " AND ".join(f'"{b}"' for b in bw_res["biwords_used"]),
                    "Biword Hits": len(bw_res["doc_ids"]),
                    "Positional Hits": len(pos_res["doc_ids"]),
                    "False Positives": len(fp_ids),
                    "False Positive Docs": ", ".join(fp_docs),
                    "False Positive IDs": fp_ids,
                }
            )
        if len(findings) >= 10:
            break
    return findings


def suggest_sample_phrases(
    docs_by_id: dict[int, DocumentRecord],
    biword_idx: BiwordIndex,
    pos_idx: PositionalIndex,
    config: PreprocessConfig,
    limit: int = 5,
) -> list[str]:
    """Return representative test phrases from the active corpus (prioritizing false positives)."""
    fps = find_biword_false_positives(docs_by_id, biword_idx, pos_idx, config)
    chosen: list[str] = [f["Phrase Query"] for f in fps[:3]]
    for bw, _ in sorted(biword_idx.postings.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(chosen) >= limit:
            break
        if bw not in chosen:
            chosen.append(bw)
    return chosen or ["information retrieval"]
