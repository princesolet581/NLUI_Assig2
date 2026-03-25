"""
problem1_visualize.py
=====================
CSL 7640 - NLU Assignment 2, Problem 1, Task 4: Visualization

This script:
    1. Loads CBOW and Skip-gram word embeddings
    2. Selects semantically interesting word groups (clusters)
    3. Projects embeddings to 2D using PCA and t-SNE
    4. Plots and saves annotated scatter plots for both models
    5. Discusses clustering differences between CBOW and Skip-gram

Word groups chosen for clustering:
    - Academic degrees  : btech, mtech, phd, msc, bsc
    - Academic roles    : student, faculty, professor, dean, director
    - Academic activity : exam, assignment, project, thesis, research
    - Admin/structure   : department, institute, hostel, library, campus
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving files
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# ----------------------------------------------------------------
# Paths
# ----------------------------------------------------------------
MODELS_DIR = "models"
VIZ_DIR    = "visualizations"
os.makedirs(VIZ_DIR, exist_ok=True)

CBOW_FILE  = os.path.join(MODELS_DIR, "cbow_d100_w4_embeddings.npy")
SG_FILE    = os.path.join(MODELS_DIR, "sg_d100_w4_n10_embeddings.npy")
VOCAB_FILE = os.path.join(MODELS_DIR, "vocab.json")

# ----------------------------------------------------------------
# Word groups for cluster analysis
# ----------------------------------------------------------------
WORD_GROUPS = {
    "Degree":    ["btech", "mtech", "phd", "msc", "bsc", "mba"],
    "Role":      ["student", "faculty", "professor", "dean", "director", "registrar"],
    "Activity":  ["exam", "assignment", "project", "thesis", "research", "seminar"],
    "Infra":     ["department", "institute", "hostel", "library", "campus", "lab"],
}

# Colour palette: one colour per group
GROUP_COLORS = {
    "Degree":   "#e74c3c",   # red
    "Role":     "#3498db",   # blue
    "Activity": "#2ecc71",   # green
    "Infra":    "#9b59b6",   # purple
}


# ================================================================
# Utilities
# ================================================================

def load_vocab(path: str):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["word2idx"], data["idx2word"]


def get_word_vectors(words: list, emb: np.ndarray,
                     word2idx: dict) -> tuple:
    """
    Return (filtered_words, matrix) where 'filtered_words' are only
    those words present in the vocabulary.
    """
    valid_words, vecs = [], []
    for w in words:
        if w in word2idx:
            valid_words.append(w)
            vecs.append(emb[word2idx[w]])
        else:
            print(f"  [SKIP] '{w}' not in vocabulary")
    if not valid_words:
        return [], np.array([])
    return valid_words, np.vstack(vecs)


def gather_all_cluster_vectors(word_groups: dict, emb: np.ndarray, word2idx: dict):
    """
    Collect all word vectors for words present in vocabulary.
    Returns:
        all_words   : list of word strings
        all_vecs    : (N, dim) numpy array
        group_labels: list of group names parallel to all_words
    """
    all_words, all_vecs, group_labels = [], [], []
    for group_name, words in word_groups.items():
        ws, vs = get_word_vectors(words, emb, word2idx)
        all_words.extend(ws)
        group_labels.extend([group_name] * len(ws))
        if len(vs):
            all_vecs.append(vs)
    if all_vecs:
        all_vecs = np.vstack(all_vecs)
    else:
        all_vecs = np.array([])
    return all_words, all_vecs, group_labels


# ================================================================
# Projection functions
# ================================================================

def project_pca(vecs: np.ndarray) -> np.ndarray:
    """Reduce to 2D with PCA (deterministic, fast)."""
    pca = PCA(n_components=2, random_state=42)
    return pca.fit_transform(vecs)


def project_tsne(vecs: np.ndarray) -> np.ndarray:
    """
    Reduce to 2D with t-SNE.
    Perplexity is capped at (n_samples - 1) / 3 to avoid errors
    when the sample count is small.
    """
    n = len(vecs)
    perp = min(30, max(5, (n - 1) // 3))
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42,
                max_iter=1000, learning_rate="auto", init="pca")
    return tsne.fit_transform(vecs)


# ================================================================
# Plotting
# ================================================================

def plot_clusters(coords: np.ndarray, words: list, group_labels: list,
                  title: str, out_path: str):
    """
    Scatter plot of 2D projected embeddings, coloured by group.
    Each point is annotated with its word.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_facecolor("#f8f9fa")
    fig.patch.set_facecolor("#ffffff")

    plotted_groups = set()
    for i, (word, group) in enumerate(zip(words, group_labels)):
        color  = GROUP_COLORS.get(group, "gray")
        label  = group if group not in plotted_groups else None
        ax.scatter(coords[i, 0], coords[i, 1], color=color,
                   s=100, edgecolors="white", linewidths=0.5,
                   label=label, zorder=3)
        ax.annotate(
            word, (coords[i, 0], coords[i, 1]),
            fontsize=9, fontweight="bold",
            xytext=(5, 5), textcoords="offset points",
            color=color,
        )
        plotted_groups.add(group)

    ax.legend(loc="best", framealpha=0.8, fontsize=10)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


# ================================================================
# Side-by-side comparison plot
# ================================================================

def plot_comparison(cbow_2d, sg_2d, words, group_labels,
                    method_name: str, out_path: str):
    """
    Two-panel figure: CBOW (left) vs Skip-gram (right) for the
    same projection method.
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharey=False)
    fig.suptitle(
        f"Word Embedding Clusters – {method_name} Projection\n"
        "(CBOW vs Skip-gram)",
        fontsize=14, fontweight="bold",
    )

    for ax, coords, model in zip(axes, [cbow_2d, sg_2d], ["CBOW", "Skip-gram"]):
        ax.set_facecolor("#f8f9fa")
        plotted_groups = set()
        for i, (word, group) in enumerate(zip(words, group_labels)):
            color = GROUP_COLORS.get(group, "gray")
            label = group if group not in plotted_groups else None
            ax.scatter(coords[i, 0], coords[i, 1], color=color,
                       s=90, edgecolors="white", linewidths=0.5,
                       label=label, zorder=3)
            ax.annotate(word, (coords[i, 0], coords[i, 1]),
                        fontsize=8, fontweight="bold",
                        xytext=(4, 4), textcoords="offset points",
                        color=color)
            plotted_groups.add(group)
        ax.legend(loc="best", framealpha=0.7, fontsize=9)
        ax.set_title(model, fontsize=12, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


# ================================================================
# Main
# ================================================================

if __name__ == "__main__":
    print("[INFO] Loading vocabulary and embeddings …")
    word2idx, idx2word = load_vocab(VOCAB_FILE)

    # Load and L2-normalise embeddings
    cbow_emb = np.load(CBOW_FILE)
    sg_emb   = np.load(SG_FILE)
    for emb in [cbow_emb, sg_emb]:
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        emb /= norms

    print("[INFO] Gathering cluster word vectors …")
    words_c, vecs_c, labels_c = gather_all_cluster_vectors(WORD_GROUPS, cbow_emb, word2idx)
    words_s, vecs_s, labels_s = gather_all_cluster_vectors(WORD_GROUPS, sg_emb,   word2idx)

    # Use the intersection of words present in BOTH models
    common_words = [w for w in words_c if w in words_s]
    if not common_words:
        print("[ERROR] No common words found in both model vocabularies. "
              "Check that training used the same vocabulary.")
        raise SystemExit(1)

    idx_c = [words_c.index(w) for w in common_words]
    idx_s = [words_s.index(w) for w in common_words]
    vecs_c_common = vecs_c[idx_c]
    vecs_s_common = vecs_s[idx_s]
    labels_common  = [labels_c[i] for i in idx_c]

    print(f"  Using {len(common_words)} words: {common_words}")

    # ---- PCA projection ----
    print("\n[INFO] Projecting with PCA …")
    cbow_pca = project_pca(vecs_c_common)
    sg_pca   = project_pca(vecs_s_common)

    plot_clusters(cbow_pca, common_words, labels_common,
                  "Word Clusters – CBOW (PCA)",
                  os.path.join(VIZ_DIR, "cbow_pca.png"))
    plot_clusters(sg_pca, common_words, labels_common,
                  "Word Clusters – Skip-gram (PCA)",
                  os.path.join(VIZ_DIR, "sg_pca.png"))
    plot_comparison(cbow_pca, sg_pca, common_words, labels_common,
                    "PCA",
                    os.path.join(VIZ_DIR, "comparison_pca.png"))

    # ---- t-SNE projection ----
    print("\n[INFO] Projecting with t-SNE …")
    cbow_tsne = project_tsne(vecs_c_common)
    sg_tsne   = project_tsne(vecs_s_common)

    plot_clusters(cbow_tsne, common_words, labels_common,
                  "Word Clusters – CBOW (t-SNE)",
                  os.path.join(VIZ_DIR, "cbow_tsne.png"))
    plot_clusters(sg_tsne, common_words, labels_common,
                  "Word Clusters – Skip-gram (t-SNE)",
                  os.path.join(VIZ_DIR, "sg_tsne.png"))
    plot_comparison(cbow_tsne, sg_tsne, common_words, labels_common,
                    "t-SNE",
                    os.path.join(VIZ_DIR, "comparison_tsne.png"))

    print("\n[DONE] All visualizations saved in 'visualizations/'.")

    # Print interpretation
    print("""
INTERPRETATION OF CLUSTERING BEHAVIOUR
=======================================
PCA (linear) highlights global structure:
  - Similar words across both models should cluster by semantic group.
  - CBOW tends to produce smoother, more averaged embeddings since it
    predicts a word from the average of context words. This can blur
    fine-grained distinctions between related words.
  - Skip-gram learns sharper, more distinct representations for rare
    or specific words because it optimizes each context word individually.

t-SNE (non-linear) reveals local neighbourhood structure:
  - Degree-related words (btech, mtech, phd) should form a tight cluster.
  - Role words (student, faculty, professor) should cluster separately.
  - Skip-gram embeddings often show tighter within-group clusters and
    clearer between-group separation, especially for content-rich rare words.
  - CBOW may merge groups that co-occur frequently in similar contexts.
""")
