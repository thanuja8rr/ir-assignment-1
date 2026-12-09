"""Dictionary Search using Binary Search Tree (BST) and B-Tree for IR."""

from __future__ import annotations

import random
import time
from collections import deque
from dataclasses import dataclass

from ir_preprocessing import InvertedIndex


@dataclass
class BSTNode:
    key: str
    postings: list[int]
    left: BSTNode | None = None
    right: BSTNode | None = None


class BinarySearchTree:
    """Iterative Binary Search Tree storing vocabulary terms and postings lists."""

    def __init__(self) -> None:
        self.root: BSTNode | None = None
        self.size: int = 0

    def insert(self, key: str, postings: list[int]) -> None:
        if self.root is None:
            self.root = BSTNode(key=key, postings=postings)
            self.size += 1
            return

        cur = self.root
        while True:
            if key == cur.key:
                cur.postings = postings
                return
            if key < cur.key:
                if cur.left is None:
                    cur.left = BSTNode(key=key, postings=postings)
                    self.size += 1
                    return
                cur = cur.left
            else:
                if cur.right is None:
                    cur.right = BSTNode(key=key, postings=postings)
                    self.size += 1
                    return
                cur = cur.right

    def search(self, key: str) -> tuple[bool, list[int], int]:
        """Return (found, postings_list, nodes_visited)."""
        cur = self.root
        visited = 0
        while cur is not None:
            visited += 1
            if key == cur.key:
                return True, cur.postings, visited
            cur = cur.left if key < cur.key else cur.right
        return False, [], visited

    def stats(self) -> dict[str, float | int]:
        if self.root is None:
            return {"size": 0, "height": 0, "avg_depth": 0.0}
        max_depth = 0
        depth_sum = 0
        count = 0
        queue: deque[tuple[BSTNode, int]] = deque([(self.root, 1)])
        while queue:
            node, depth = queue.popleft()
            count += 1
            depth_sum += depth
            if depth > max_depth:
                max_depth = depth
            if node.left is not None:
                queue.append((node.left, depth + 1))
            if node.right is not None:
                queue.append((node.right, depth + 1))
        return {
            "size": count,
            "height": max_depth,
            "avg_depth": round(depth_sum / max(1, count), 2),
        }


class BTreeNode:
    def __init__(self, leaf: bool = False) -> None:
        self.leaf: bool = leaf
        self.keys: list[str] = []
        self.values: list[list[int]] = []
        self.children: list[BTreeNode] = []


class BTree:
    """Balanced multi-way B-Tree (minimum degree t) for IR dictionary lookup."""

    def __init__(self, t: int = 4) -> None:
        if t < 2:
            raise ValueError("B-Tree minimum degree t must be >= 2")
        self.t: int = t
        self.root: BTreeNode = BTreeNode(leaf=True)
        self.size: int = 0

    def search(self, key: str) -> tuple[bool, list[int], int, int]:
        """Return (found, postings_list, nodes_visited, key_comparisons)."""
        node = self.root
        nodes_visited = 0
        key_comps = 0
        while True:
            nodes_visited += 1
            # Binary search within node.keys for speed & realistic multi-way comparison
            lo, hi = 0, len(node.keys) - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                key_comps += 1
                mid_key = node.keys[mid]
                if key == mid_key:
                    return True, node.values[mid], nodes_visited, key_comps
                if key < mid_key:
                    hi = mid - 1
                else:
                    lo = mid + 1
            if node.leaf:
                return False, [], nodes_visited, key_comps
            node = node.children[lo]

    def insert(self, key: str, postings: list[int]) -> None:
        root = self.root
        if len(root.keys) == 2 * self.t - 1:
            new_root = BTreeNode(leaf=False)
            new_root.children.append(self.root)
            self._split_child(new_root, 0)
            self.root = new_root
            self._insert_non_full(new_root, key, postings)
        else:
            self._insert_non_full(root, key, postings)

    def _split_child(self, parent: BTreeNode, idx: int) -> None:
        t = self.t
        full_child = parent.children[idx]
        sibling = BTreeNode(leaf=full_child.leaf)

        parent.keys.insert(idx, full_child.keys[t - 1])
        parent.values.insert(idx, full_child.values[t - 1])
        parent.children.insert(idx + 1, sibling)

        sibling.keys = full_child.keys[t:]
        sibling.values = full_child.values[t:]
        full_child.keys = full_child.keys[: t - 1]
        full_child.values = full_child.values[: t - 1]

        if not full_child.leaf:
            sibling.children = full_child.children[t:]
            full_child.children = full_child.children[:t]

    def _insert_non_full(self, node: BTreeNode, key: str, postings: list[int]) -> None:
        while True:
            # Check if key already exists in current node
            i = len(node.keys) - 1
            if node.leaf:
                while i >= 0 and key < node.keys[i]:
                    i -= 1
                if i >= 0 and node.keys[i] == key:
                    node.values[i] = postings
                    return
                node.keys.insert(i + 1, key)
                node.values.insert(i + 1, postings)
                self.size += 1
                return
            else:
                while i >= 0 and key < node.keys[i]:
                    i -= 1
                if i >= 0 and node.keys[i] == key:
                    node.values[i] = postings
                    return
                child_idx = i + 1
                if len(node.children[child_idx].keys) == 2 * self.t - 1:
                    self._split_child(node, child_idx)
                    if key == node.keys[child_idx]:
                        node.values[child_idx] = postings
                        return
                    if key > node.keys[child_idx]:
                        child_idx += 1
                node = node.children[child_idx]

    def stats(self) -> dict[str, float | int]:
        height = 0
        node_count = 0
        total_keys = 0
        queue: deque[tuple[BTreeNode, int]] = deque([(self.root, 1)])
        while queue:
            node, depth = queue.popleft()
            node_count += 1
            total_keys += len(node.keys)
            if depth > height:
                height = depth
            for child in node.children:
                queue.append((child, depth + 1))
        return {
            "size": total_keys,
            "height": height,
            "node_count": node_count,
            "min_degree_t": self.t,
            "max_keys_per_node": 2 * self.t - 1,
        }


def build_dictionary_trees(
    index: InvertedIndex,
    btree_t: int = 4,
    insertion_order: str = "corpus",
) -> dict:
    """Build BST and B-Tree from the inverted index vocabulary."""
    # Determine insertion order
    if insertion_order == "corpus":
        ordered_terms: list[str] = []
        seen: set[str] = set()
        for doc_id in sorted(index.doc_tokens):
            for tok in index.doc_tokens[doc_id]:
                if tok not in seen and tok in index.postings:
                    seen.add(tok)
                    ordered_terms.append(tok)
    elif insertion_order == "shuffled":
        ordered_terms = list(index.postings.keys())
        rng = random.Random(42)
        rng.shuffle(ordered_terms)
    else:  # "sorted"
        ordered_terms = sorted(index.postings.keys())

    t0 = time.perf_counter()
    bst = BinarySearchTree()
    for term in ordered_terms:
        bst.insert(term, index.postings[term])
    bst_build_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    btree = BTree(t=btree_t)
    for term in ordered_terms:
        btree.insert(term, index.postings[term])
    btree_build_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "bst": bst,
        "btree": btree,
        "bst_build_ms": round(bst_build_ms, 3),
        "btree_build_ms": round(btree_build_ms, 3),
        "bst_stats": bst.stats(),
        "btree_stats": btree.stats(),
        "insertion_order": insertion_order,
    }


def _intersect_sorted_lists(lists: list[list[int]]) -> list[int]:
    if not lists or any(not lst for lst in lists):
        return []
    ordered = sorted(lists, key=len)
    result = ordered[0]
    for nxt in ordered[1:]:
        i = j = 0
        merged: list[int] = []
        while i < len(result) and j < len(nxt):
            if result[i] == nxt[j]:
                merged.append(result[i])
                i += 1
                j += 1
            elif result[i] < nxt[j]:
                i += 1
            else:
                j += 1
        result = merged
        if not result:
            break
    return result


def benchmark_tree_queries(
    bst: BinarySearchTree,
    btree: BTree,
    normalized_queries: list[tuple[str, list[str]]],
    repeats: int = 500,
) -> dict:
    """Measure dictionary query search time and full postings retrieval time for BST vs B-Tree."""
    rows: list[dict] = []

    for raw_query, terms in normalized_queries:
        if not terms:
            continue

        # 1. BST Pure Dictionary Search Time
        bst_nodes = 0
        bst_found_count = 0
        t0 = time.perf_counter_ns()
        for _ in range(repeats):
            for term in terms:
                found, _, visited = bst.search(term)
            # capture metrics on last pass
        bst_search_ns = (time.perf_counter_ns() - t0) / repeats

        for term in terms:
            found, _, visited = bst.search(term)
            bst_nodes += visited
            if found:
                bst_found_count += 1

        # 2. BST Full Retrieval Time (search + postings intersection)
        t1 = time.perf_counter_ns()
        matched_bst: list[int] = []
        for _ in range(repeats):
            lists_bst: list[list[int]] = []
            for term in terms:
                _, p, _ = bst.search(term)
                lists_bst.append(p)
            matched_bst = _intersect_sorted_lists(lists_bst)
        bst_retrieval_ns = (time.perf_counter_ns() - t1) / repeats

        # 3. B-Tree Pure Dictionary Search Time
        btree_nodes = 0
        btree_comps = 0
        t2 = time.perf_counter_ns()
        for _ in range(repeats):
            for term in terms:
                btree.search(term)
        btree_search_ns = (time.perf_counter_ns() - t2) / repeats

        for term in terms:
            _, _, visited, comps = btree.search(term)
            btree_nodes += visited
            btree_comps += comps

        # 4. B-Tree Full Retrieval Time
        t3 = time.perf_counter_ns()
        matched_btree: list[int] = []
        for _ in range(repeats):
            lists_bt: list[list[int]] = []
            for term in terms:
                _, p, _, _ = btree.search(term)
                lists_bt.append(p)
            matched_btree = _intersect_sorted_lists(lists_bt)
        btree_retrieval_ns = (time.perf_counter_ns() - t3) / repeats

        bst_s_us = bst_search_ns / 1000.0
        bt_s_us = btree_search_ns / 1000.0
        bst_r_us = bst_retrieval_ns / 1000.0
        bt_r_us = btree_retrieval_ns / 1000.0
        faster = "B-Tree" if bt_s_us < bst_s_us else "BST"

        rows.append(
            {
                "Query": raw_query,
                "Normalized Terms": ", ".join(terms),
                "Terms Found": f"{bst_found_count}/{len(terms)}",
                "Docs Matched": len(matched_btree),
                "BST Search (µs)": round(bst_s_us, 3),
                "B-Tree Search (µs)": round(bt_s_us, 3),
                "BST Retrieval (µs)": round(bst_r_us, 3),
                "B-Tree Retrieval (µs)": round(bt_r_us, 3),
                "BST Nodes Visited": bst_nodes,
                "B-Tree Nodes Visited": btree_nodes,
                "B-Tree Key Comps": btree_comps,
                "Faster Lookup": faster,
                "matched_doc_ids": matched_bst,
            }
        )

    avg_bst_search = sum(r["BST Search (µs)"] for r in rows) / max(1, len(rows))
    avg_bt_search = sum(r["B-Tree Search (µs)"] for r in rows) / max(1, len(rows))
    avg_bst_ret = sum(r["BST Retrieval (µs)"] for r in rows) / max(1, len(rows))
    avg_bt_ret = sum(r["B-Tree Retrieval (µs)"] for r in rows) / max(1, len(rows))
    avg_bst_nodes = sum(r["BST Nodes Visited"] for r in rows) / max(1, len(rows))
    avg_bt_nodes = sum(r["B-Tree Nodes Visited"] for r in rows) / max(1, len(rows))

    return {
        "rows": rows,
        "summary": {
            "avg_bst_search_us": round(avg_bst_search, 3),
            "avg_btree_search_us": round(avg_bt_search, 3),
            "avg_bst_retrieval_us": round(avg_bst_ret, 3),
            "avg_btree_retrieval_us": round(avg_bt_ret, 3),
            "avg_bst_nodes": round(avg_bst_nodes, 2),
            "avg_btree_nodes": round(avg_bt_nodes, 2),
            "search_winner": "B-Tree" if avg_bt_search < avg_bst_search else "BST",
            "node_winner": "B-Tree" if avg_bt_nodes < avg_bst_nodes else "BST",
        },
    }
