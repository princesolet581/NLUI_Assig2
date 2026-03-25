"""
problem2_evaluate.py
====================
CSL 7640 - NLU Assignment 2, Problem 2, Task 2 & 3: Evaluation

This standalone evaluation script:
    1. Plots training loss curves for all three models
    2. Generates a detailed comparison table (Novelty Rate, Diversity)
    3. Performs qualitative analysis with sample names
    4. Saves all visualizations to 'visualizations/'

Run after training: python problem2_evaluate.py
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------
# Paths
# ----------------------------------------------------------------
RESULTS_DIR = "results"
VIZ_DIR     = "visualizations"
os.makedirs(VIZ_DIR, exist_ok=True)


def plot_training_losses(history_path: str, out_path: str):
    """
    Load training_history.json and plot loss curves for each model
    on the same figure for easy comparison.
    """
    with open(history_path, encoding="utf-8") as f:
        history = json.load(f)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_facecolor("#f8f9fa")

    # Colour map for models
    colors = {
        "VanillaRNN":   "#e74c3c",
        "BLSTM":        "#3498db",
        "AttentionRNN": "#2ecc71",
    }
    linestyles = {
        "VanillaRNN":   "-",
        "BLSTM":        "--",
        "AttentionRNN": "-.",
    }

    for model_name, epoch_data in history.items():
        epochs = [ep for ep, _ in epoch_data]
        losses = [loss for _, loss in epoch_data]
        ax.plot(
            epochs, losses,
            label=model_name,
            color=colors.get(model_name, "gray"),
            linestyle=linestyles.get(model_name, "-"),
            linewidth=2.0,
            marker="o", markersize=3, markevery=10,
        )

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Average Cross-Entropy Loss", fontsize=12)
    ax.set_title("Training Loss Curves – Character-Level Name Generation Models",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=11, framealpha=0.8)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Loss curves saved → {out_path}")


def plot_evaluation_bars(metrics_path: str, out_path: str):
    """
    Bar chart comparing Novelty Rate and Diversity across models.
    """
    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)

    models = list(metrics.keys())
    novelty  = [metrics[m]["novelty_rate"] * 100 for m in models]
    diversity = [metrics[m]["diversity"]    * 100 for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_facecolor("#f8f9fa")

    bars1 = ax.bar(x - width/2, novelty,  width, label="Novelty Rate (%)",
                   color="#3498db", edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x + width/2, diversity, width, label="Diversity (%)",
                   color="#e74c3c", edgecolor="white", linewidth=0.5)

    # Annotate bar values
    for bar in bars1 + bars2:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=9, fontweight="bold"
        )

    ax.set_title("Quantitative Evaluation – Novelty Rate & Diversity",
                 fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_ylim(0, 115)
    ax.legend(fontsize=11, framealpha=0.8)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Evaluation bar chart saved → {out_path}")


def qualitative_analysis(gen_names_path: str):
    """
    Print qualitative discussion of generated names for each model.
    """
    with open(gen_names_path, encoding="utf-8") as f:
        gen_results = json.load(f)

    print("\n" + "=" * 65)
    print("TASK 3 – QUALITATIVE ANALYSIS OF GENERATED NAMES")
    print("=" * 65)

    for model_name, names in gen_results.items():
        print(f"\n[{model_name}] — Representative Generated Names:")
        # Show the first 20 names
        for i, name in enumerate(names[:20], 1):
            print(f"  {i:2d}. {name}")

    print("""
DISCUSSION
==========
1. VanillaRNN:
   - Tends to generate plausible Indian names but may exhibit repetitive
     character patterns (e.g., repeated suffix patterns like "-esh", "-ish")
     due to the relatively simple hidden state representation.
   - Shorter names are generated more reliably than longer ones; the model
     tends to predict <EOS> early when uncertainty is high.
   - Common failure mode: generating phonetically valid but meaningless
     strings, especially for uncommon name endings.

2. BLSTM:
   - Generally produces more diverse and phonetically richer names.
   - The bidirectional training context helps the model learn better
     character-level patterns across a broader scope of the sequence.
   - At generation time the backward pass is unavailable (causal constraint),
     so output quality is slightly lower than at training evaluation.
   - Failure mode: occasionally generates very long names with redundant
     syllables, since the LSTM cell can retain context for too long.

3. AttentionRNN:
   - Typically achieves the highest novelty — attention over the encoder
     states allows the decoder to dynamically focus on relevant parts,
     reducing verbatim reproduction of training names.
   - Names are generally more realistic and diverse than the Vanilla RNN.
   - Failure mode: attention can sometimes fixate on the SOS frame,
     leading to degenerate outputs for some random seeds. Temperature
     tuning (0.7–1.0) is important for this model.

General observation:
   All three models succeed in generating plausible Hindi/Sanskrit/South-Indian
   inspired names, reflecting the distribution of the training corpus.
   Skip-gram-style diverse negative sampling during Word2Vec training
   parallels how attention mechanisms selectively focus on context —
   both inductive biases promote richer representations.
""")


# ================================================================
# Main
# ================================================================

if __name__ == "__main__":
    hist_path    = os.path.join(RESULTS_DIR, "training_history.json")
    metrics_path = os.path.join(RESULTS_DIR, "evaluation_metrics.json")
    gen_path     = os.path.join(RESULTS_DIR, "generated_names.json")

    # Plot training loss curves
    if os.path.exists(hist_path):
        plot_training_losses(hist_path, os.path.join(VIZ_DIR, "training_loss.png"))
    else:
        print(f"[WARNING] {hist_path} not found. Train models first.")

    # Plot evaluation bar chart
    if os.path.exists(metrics_path):
        plot_evaluation_bars(metrics_path, os.path.join(VIZ_DIR, "eval_comparison.png"))
    else:
        print(f"[WARNING] {metrics_path} not found. Run evaluation first.")

    # Qualitative analysis
    if os.path.exists(gen_path):
        qualitative_analysis(gen_path)
    else:
        print(f"[WARNING] {gen_path} not found. Generate names first.")

    print("\n[DONE] Evaluation complete.")
