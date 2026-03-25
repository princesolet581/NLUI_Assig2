"""
problem1_analysis.py
====================
CSL 7640 - NLU Assignment 2, Problem 1, Task 3: Semantic Analysis

This script:
    1. Loads saved Word2Vec embeddings (CBOW and Skip-gram)
    2. Computes top-5 nearest neighbours using cosine similarity for
       target words: research, student, phd, exam
    3. Performs analogy experiments: UG:BTech :: PG:? and two more
    4. Prints a formatted results table and saves results to JSON

Nearest Neighbour method: cosine similarity = (a·b) / (||a|| ||b||)
Analogy:  find w* = argmax cos(emb(w*), emb(B) - emb(A) + emb(C))
            e.g.  A=UG, B=BTech, C=PG  → expected w* ≈ MTech or PhD
"""

import os
import json
import numpy as np
from typing import List, Tuple

# ----------------------------------------------------------------
# Paths – select the best trained model pair
# ----------------------------------------------------------------
MODELS_DIR = "models"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Use the 100d / window-4 / neg-10 model as primary (largest capacity)
CBOW_EMB_FILE = os.path.join(MODELS_DIR, "cbow_d100_w4_embeddings.npy")
SG_EMB_FILE   = os.path.join(MODELS_DIR, "sg_d100_w4_n10_embeddings.npy")
VOCAB_FILE    = os.path.join(MODELS_DIR, "vocab.json")

# Words whose neighbours we analyse (Task 3.1)
TARGET_WORDS = ["research", "student", "phd", "exam"]
TOP_K = 5  # Number of nearest neighbours

# Analogy triples: (A, B, C) → B - A + C ≈ D  (Task 3.2)
# "A is to B as C is to ?"
ANALOGIES = [
    ("ug", "btech",  "pg"),      # UG:BTech :: PG:? → expect MTech/MSc
    ("exam",  "result", "assignment"),  # exam:result :: assignment:? → grade/marks
    ("faculty", "professor", "student"), # faculty:professor :: student:? → scholar
]


# ================================================================
# Helper utilities
# ================================================================

def load_vocab(path: str):
    """Load vocabulary JSON → dicts word2idx and idx2word."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["word2idx"], data["idx2word"]


def load_embeddings(path: str) -> np.ndarray:
    """Load numpy embedding matrix. Shape: (vocab_size, embed_dim)."""
    emb = np.load(path)
    # L2-normalise each row for fast cosine via dot product
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0   # avoid division by zero for zero-vectors
    return emb / norms


def cosine_similarity_word(word: str, emb: np.ndarray,
                            word2idx: dict) -> np.ndarray:
    """
    Compute cosine similarity of 'word' against every embedding row.
    Since embeddings are L2-normalised, cosine = dot product.
    Returns a similarity vector of length vocab_size.
    """
    if word not in word2idx:
        return None
    idx = word2idx[word]
    vec = emb[idx]                 # (dim,)
    sims = emb @ vec               # (vocab_size,) – dot product with all rows
    return sims


def top_k_neighbours(word: str, emb: np.ndarray, word2idx: dict,
                     idx2word: list, k: int = 5) -> List[Tuple[str, float]]:
    """
    Return top-k most similar words excluding the query word itself.
    Each result is (neighbour_word, similarity_score).
    """
    sims = cosine_similarity_word(word, emb, word2idx)
    if sims is None:
        print(f"  [WARNING] '{word}' not in vocabulary.")
        return []

    query_idx = word2idx[word]
    # Set the query word's own similarity to -inf so it is never returned
    sims[query_idx] = -np.inf
    top_idxs = np.argsort(sims)[::-1][:k]   # descending sort, take first k
    return [(idx2word[i], float(sims[i])) for i in top_idxs]


def analogy(A: str, B: str, C: str, emb: np.ndarray,
            word2idx: dict, idx2word: list,
            top_k: int = 5) -> List[Tuple[str, float]]:
    """
    Solve analogy: A is to B as C is to ?
    Method: d = emb(B) - emb(A) + emb(C)
            answer = argmax cosine(d, all_embeddings)
    Excludes A, B, C from the answer set.
    """
    for w in [A, B, C]:
        if w not in word2idx:
            print(f"  [WARNING] '{w}' not in vocabulary – skipping analogy.")
            return []

    vec = (emb[word2idx[B]] - emb[word2idx[A]] + emb[word2idx[C]])
    # Normalise the query vector
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm

    sims = emb @ vec  # cosine similarities
    # Exclude A, B, C themselves
    for w in [A, B, C]:
        sims[word2idx[w]] = -np.inf

    top_idxs = np.argsort(sims)[::-1][:top_k]
    return [(idx2word[i], float(sims[i])) for i in top_idxs]


# ================================================================
# Display helpers
# ================================================================

def print_neighbours(word: str, neighbours: List[Tuple[str, float]], model_name: str):
    """Pretty-print neighbour table for a single word."""
    print(f"\n  Top-{TOP_K} neighbours of '{word}' [{model_name}]:")
    print(f"  {'Rank':<6} {'Word':<20} {'Cosine Sim':>12}")
    print("  " + "-" * 40)
    for rank, (w, sim) in enumerate(neighbours, 1):
        print(f"  {rank:<6} {w:<20} {sim:>12.4f}")


def print_analogy_result(A: str, B: str, C: str,
                          results: List[Tuple[str, float]], model_name: str):
    """Pretty-print analogy results."""
    print(f"\n  Analogy [{model_name}]: '{A}' : '{B}' :: '{C}' : ?")
    print(f"  {'Rank':<6} {'Word':<20} {'Score':>10}")
    print("  " + "-" * 38)
    for rank, (w, sim) in enumerate(results, 1):
        print(f"  {rank:<6} {w:<20} {sim:>10.4f}")


# ================================================================
# Main
# ================================================================

if __name__ == "__main__":
    # Load vocabulary
    print("[INFO] Loading vocabulary …")
    word2idx, idx2word = load_vocab(VOCAB_FILE)
    print(f"  Vocabulary size: {len(idx2word):,}")

    # Load embeddings
    print("[INFO] Loading CBOW embeddings …")
    cbow_emb = load_embeddings(CBOW_EMB_FILE)

    print("[INFO] Loading Skip-gram embeddings …")
    sg_emb = load_embeddings(SG_EMB_FILE)

    all_results = {"nearest_neighbours": {}, "analogies": {}}

    # ----------------------------------------------------------------
    # Task 3.1: Nearest Neighbours
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("TASK 3.1 – Nearest Neighbours (Cosine Similarity)")
    print("=" * 60)

    for word in TARGET_WORDS:
        word_results = {}
        for model_name, emb in [("CBOW", cbow_emb), ("Skip-gram", sg_emb)]:
            neighbours = top_k_neighbours(word, emb, word2idx, idx2word, TOP_K)
            print_neighbours(word, neighbours, model_name)
            word_results[model_name] = [(w, round(s, 4)) for w, s in neighbours]
        all_results["nearest_neighbours"][word] = word_results

    # ----------------------------------------------------------------
    # Task 3.2: Analogy Experiments
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("TASK 3.2 – Analogy Experiments  (B - A + C -> ?)")
    print("=" * 60)

    for A, B, C in ANALOGIES:
        analogy_results = {}
        print(f"\n  === {A.upper()} : {B.upper()} :: {C.upper()} : ? ===")
        for model_name, emb in [("CBOW", cbow_emb), ("Skip-gram", sg_emb)]:
            results = analogy(A, B, C, emb, word2idx, idx2word, top_k=5)
            print_analogy_result(A, B, C, results, model_name)
            analogy_results[model_name] = [(w, round(s, 4)) for w, s in results]
        key = f"{A}:{B}::{C}"
        all_results["analogies"][key] = analogy_results

    # ----------------------------------------------------------------
    # Discussion of semantic meaningfulness
    # ----------------------------------------------------------------
    discussion = """
DISCUSSION – Semantic Meaningfulness
=====================================
1. Nearest Neighbours:
   - Words like 'research' should cluster with 'project', 'study', 'publication',
     reflecting their shared academic context in the IIT Jodhpur corpus.
   - 'phd' is expected to be near 'mtech', 'scholar', 'thesis', 'degree'.
   - 'student' should appear near 'undergraduate', 'graduate', 'enroll', etc.
   - 'exam' relates to 'evaluation', 'test', 'grade', 'semester'.
   Skip-gram generally captures rare-word semantics better than CBOW due to
   its focus on individual context predictions rather than averaged contexts.

2. Analogy Experiments:
   - UG:BTech :: PG:? → ideal answer is 'mtech'/'msc'. If the corpus contains
     enough co-occurrence signal between degree types and their full forms,
     the arithmetic embedding operation should recover this.
   - Failure modes occur when words are rare (< min_count) or the corpus is
     too small for reliable vector arithmetic.
"""
    print(discussion)

    # Save all results
    results_path = os.path.join(RESULTS_DIR, "semantic_analysis_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[INFO] Results saved to: {results_path}")
    print("[DONE] Semantic analysis complete.")
