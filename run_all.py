# CSL 7640 NLU Assignment 2 – Runner Script
# ==========================================
# Convenience script to run the full pipeline in order.
# Edit the paths / flags as needed.
#
# Usage:
#   python run_all.py
#
# Requirements: pip install -r requirements.txt
# PDF files: place in the 'data/' folder before running Problem 1.

import subprocess
import sys

python = sys.executable


def run(cmd: list, description: str):
    print(f"\n{'='*60}")
    print(f"  RUNNING: {description}")
    print(f"  Command: {' '.join(cmd)}")
    print("=" * 60)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"[ERROR] Step failed: {description}")
        raise SystemExit(result.returncode)
    print(f"[OK] {description} complete.")


if __name__ == "__main__":

    # ===========================
    # PROBLEM 1: Word Embeddings
    # ===========================

    # Task 1: Preprocess corpus (reads PDFs from data/)
    run([python, "problem1_preprocess.py"],
        "Problem 1 – Task 1: Corpus Preprocessing")

    # Task 2: Train CBOW and Skip-gram models
    run([python, "problem1_train.py"],
        "Problem 1 – Task 2: Word2Vec Model Training")

    # Task 3: Semantic analysis (nearest neighbours + analogies)
    run([python, "problem1_analysis.py"],
        "Problem 1 – Task 3: Semantic Analysis")

    # Task 4: Visualization (PCA + t-SNE cluster plots)
    run([python, "problem1_visualize.py"],
        "Problem 1 – Task 4: Embedding Visualization")

    # ===========================
    # PROBLEM 2: Name Generation
    # ===========================

    # Task 0+1+2+3: Train, generate, evaluate all RNN models
    run([python, "problem2_models.py", "--all"],
        "Problem 2 – Tasks 1-3: Train + Generate + Evaluate")

    # Extra visualizations and qualitative discussion
    run([python, "problem2_evaluate.py"],
        "Problem 2 – Evaluation Visualizations")

    print("\n" + "=" * 60)
    print("  ALL STEPS COMPLETE!")
    print("  Outputs:")
    print("    corpus/cleaned_corpus.txt   – cleaned IIT Jodhpur corpus")
    print("    models/                     – trained model checkpoints")
    print("    results/                    – JSON analysis results")
    print("    visualizations/             – all figures (PNG)")
    print("=" * 60)
