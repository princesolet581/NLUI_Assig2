"""
problem1_train.py
=================
CSL 7640 - NLU Assignment 2, Problem 1, Task 2: Model Training

This script:
    1. Loads the cleaned corpus from 'corpus/cleaned_corpus.txt'
    2. Builds a vocabulary with frequency-based subsampling
    3. Trains Word2Vec CBOW and Skip-gram (with Negative Sampling)
       models from scratch in PyTorch
    4. Experiments with different hyperparameter combinations
       (embedding dim, window size, negative samples)
    5. Saves trained models and embeddings for downstream tasks

Architecture:
    CBOW:      Context words → average embedding → predict centre word
    Skip-gram: Centre word   → predict each context word via NEG sampling

Dependencies: torch, numpy, tqdm
"""

import os
import json
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from tqdm import tqdm

# ----------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ----------------------------------------------------------------
# Paths
# ----------------------------------------------------------------
CORPUS_FILE = os.path.join("corpus", "cleaned_corpus.txt")
MODELS_DIR  = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# ----------------------------------------------------------------
# Hyperparameter grid to experiment with
# ----------------------------------------------------------------
HYPERPARAMS = [
    # (embed_dim, window_size, neg_samples)
    (50,  2, 5),
    (100, 4, 5),
    (100, 4, 10),
]
EPOCHS = 5         # Increase for better quality; 5 is good for demo
BATCH_SIZE = 512
MIN_COUNT  = 2     # Ignore words appearing fewer than MIN_COUNT times
SUBSAMPLE_T = 1e-4 # Subsampling threshold (like original Word2Vec)


# ================================================================
# 1. Vocabulary & Corpus Utilities
# ================================================================

class Vocabulary:
    """
    Maps words ↔ integer indices.  Provides:
      - Frequency-based subsampling probability for each token
      - Negative-sampling distribution (unigram^0.75)
    """

    def __init__(self, tokens: list, min_count: int = MIN_COUNT):
        # Count raw frequencies
        freq = Counter(tokens)
        # Filter rare words
        freq = {w: c for w, c in freq.items() if c >= min_count}
        # Build index maps (reserve 0 for <UNK>)
        self.word2idx = {"<UNK>": 0}
        self.idx2word = ["<UNK>"]
        for w in freq:
            self.word2idx[w] = len(self.idx2word)
            self.idx2word.append(w)
        self.vocab_size = len(self.idx2word)
        self.freq = freq

        # ---- Subsampling probability p_discard(w) ----
        total = sum(freq.values())
        self.keep_prob = {}
        for w, c in freq.items():
            z = c / total  # relative frequency
            # Original Word2Vec formula
            p_keep = (math.sqrt(z / SUBSAMPLE_T) + 1) * (SUBSAMPLE_T / z)
            self.keep_prob[self.word2idx[w]] = min(p_keep, 1.0)
        self.keep_prob[0] = 1.0  # Always keep <UNK>

        # ---- Negative-sampling distribution (unigram^0.75) ----
        counts_arr = np.array(
            [freq.get(self.idx2word[i], 1) for i in range(self.vocab_size)],
            dtype=np.float32,
        )
        counts_arr[0] = 0  # never sample <UNK> as negative
        counts_arr = counts_arr ** 0.75
        self.neg_table = counts_arr / counts_arr.sum()

    def encode(self, word: str) -> int:
        return self.word2idx.get(word, 0)

    def sample_negatives(self, k: int, exclude: set) -> list:
        """Sample k negative indices avoiding 'exclude' set."""
        negs = []
        while len(negs) < k:
            sample = int(np.random.choice(self.vocab_size, p=self.neg_table))
            if sample not in exclude:
                negs.append(sample)
        return negs

    def save(self, path: str):
        data = {
            "word2idx": self.word2idx,
            "idx2word": self.idx2word,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        obj = cls.__new__(cls)
        obj.word2idx = data["word2idx"]
        obj.idx2word = data["idx2word"]
        obj.vocab_size = len(obj.idx2word)
        return obj


def load_corpus(path: str) -> list:
    """
    Read the cleaned corpus file.
    Returns a 2-D list: list of sentences, each sentence is a list of words.
    """
    sentences = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            words = line.strip().split()
            if words:
                sentences.append(words)
    return sentences


def encode_and_subsample(sentences: list, vocab: Vocabulary) -> list:
    """
    Convert word sentences to index sentences, applying subsampling
    to remove frequent (uninformative) words.
    """
    encoded = []
    for sent in sentences:
        idx_sent = []
        for w in sent:
            idx = vocab.encode(w)
            # Keep with probability keep_prob[idx]
            if random.random() < vocab.keep_prob.get(idx, 1.0):
                idx_sent.append(idx)
        if len(idx_sent) > 1:  # need at least 2 tokens for a (center, context) pair
            encoded.append(idx_sent)
    return encoded


# ================================================================
# 2. Dataset Classes
# ================================================================

class CBOWDataset(Dataset):
    """
    Generates (context_indices, target_index) pairs.
    Context = average of 'window' words on each side of a centre word.
    """

    def __init__(self, encoded_sentences: list, window: int, vocab_size: int):
        self.samples = []   # list of (context_list, target)
        for sent in encoded_sentences:
            for i, target in enumerate(sent):
                # Collect context words within window
                ctx = [
                    sent[j]
                    for j in range(max(0, i - window), min(len(sent), i + window + 1))
                    if j != i
                ]
                if ctx:
                    self.samples.append((ctx, target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ctx, target = self.samples[idx]
        return ctx, target


def cbow_collate(batch):
    """Custom collate: pad context to fixed length, stack targets."""
    ctxs, targets = zip(*batch)
    max_len = max(len(c) for c in ctxs)
    # Pad with 0 (<UNK>); we'll average only the actual context positions
    padded = [c + [0] * (max_len - len(c)) for c in ctxs]
    lengths = [len(c) for c in ctxs]
    return (
        torch.tensor(padded, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.float),
        torch.tensor(targets, dtype=torch.long),
    )


class SkipgramDataset(Dataset):
    """
    Generates (centre, positive_context) pairs for Skip-gram.
    Negative samples are created dynamically inside the training loop.
    """

    def __init__(self, encoded_sentences: list, window: int):
        self.samples = []
        for sent in encoded_sentences:
            for i, center in enumerate(sent):
                for j in range(max(0, i - window), min(len(sent), i + window + 1)):
                    if j != i:
                        self.samples.append((center, sent[j]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# ================================================================
# 3. Neural Network Models
# ================================================================

class CBOW(nn.Module):
    """
    Continuous Bag of Words model.
    Architecture:
        Input  : averaged embedding of context words  [batch, embed_dim]
        Hidden : linear projection (embed_dim → vocab_size)
        Output : log-softmax over vocabulary
    We use CrossEntropyLoss which fuses softmax + NLL internally.
    """

    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        # Embedding table for context (input) words
        self.embeddings = nn.Embedding(vocab_size, embed_dim)
        # Output projection to vocabulary logits
        self.linear = nn.Linear(embed_dim, vocab_size)
        self._init_weights()

    def _init_weights(self):
        """Uniform initialization in [-0.5/dim, 0.5/dim] (original W2V style)."""
        nn.init.uniform_(self.embeddings.weight, -0.5 / self.embeddings.embedding_dim,
                         0.5 / self.embeddings.embedding_dim)
        nn.init.zeros_(self.linear.bias)

    def forward(self, ctx_ids, lengths):
        """
        ctx_ids : (batch, max_ctx_len) – padded context word indices
        lengths  : (batch,)            – actual context sizes for averaging
        Returns: logits (batch, vocab_size)
        """
        embeds = self.embeddings(ctx_ids)        # (batch, max_len, dim)
        # Mean-pool only over actual context positions
        summed = embeds.sum(dim=1)               # (batch, dim)
        averaged = summed / lengths.unsqueeze(1) # (batch, dim)
        logits = self.linear(averaged)           # (batch, vocab_size)
        return logits

    def get_embedding(self, idx: int) -> np.ndarray:
        """Return numpy embedding vector for a single word index."""
        with torch.no_grad():
            return self.embeddings.weight[idx].cpu().numpy()


class SkipgramNEG(nn.Module):
    """
    Skip-gram model trained with Negative Sampling (NEG).
    Architecture:
        Two separate embedding tables:
          - in_embed  : the centre-word embeddings (what we keep at the end)
          - out_embed : the context/output embeddings
        Loss: Binary cross-entropy on positive (label=1) and
              negative (label=0) (centre, context) pairs.
    """

    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.in_embed  = nn.Embedding(vocab_size, embed_dim)  # centre words
        self.out_embed = nn.Embedding(vocab_size, embed_dim)  # context words
        self._init_weights()

    def _init_weights(self):
        r = 0.5 / self.in_embed.embedding_dim
        nn.init.uniform_(self.in_embed.weight,  -r, r)
        nn.init.uniform_(self.out_embed.weight, -r, r)

    def forward(self, center_ids, context_ids):
        """
        center_ids  : (batch,) – centre word indices
        context_ids : (batch, 1 + neg_k) – col 0 = positive, rest = negatives
        Returns: loss scalar
        """
        # centre embedding: (batch, dim)
        center_emb = self.in_embed(center_ids)
        # context embeddings: (batch, 1+neg_k, dim)
        ctx_emb = self.out_embed(context_ids)

        # Dot product: (batch, 1+neg_k)
        scores = torch.bmm(ctx_emb, center_emb.unsqueeze(2)).squeeze(2)

        # Labels: 1 for positive (col 0), 0 for negatives
        labels = torch.zeros_like(scores)
        labels[:, 0] = 1.0

        # Binary cross-entropy with logits
        loss = nn.functional.binary_cross_entropy_with_logits(scores, labels)
        return loss

    def get_embedding(self, idx: int) -> np.ndarray:
        """Return numpy in-embedding vector for word index."""
        with torch.no_grad():
            return self.in_embed.weight[idx].cpu().numpy()


# ================================================================
# 4. Training Loops
# ================================================================

def train_cbow(vocab: Vocabulary, encoded: list, embed_dim: int,
               window: int, epochs: int, batch_size: int, device: torch.device) -> CBOW:
    """Full CBOW training loop. Returns trained model."""
    dataset = CBOWDataset(encoded, window, vocab.vocab_size)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                         collate_fn=cbow_collate, num_workers=0)

    model = CBOW(vocab.vocab_size, embed_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    print(f"  CBOW | dim={embed_dim} | window={window} | "
          f"{sum(p.numel() for p in model.parameters()):,} trainable params")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for ctx_ids, lengths, targets in tqdm(loader,
                                              desc=f"  Epoch {epoch}/{epochs}",
                                              leave=False):
            ctx_ids = ctx_ids.to(device)
            lengths = lengths.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(ctx_ids, lengths)
            loss   = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg = total_loss / len(loader) if loader else float("nan")
        print(f"    Epoch {epoch}: avg loss = {avg:.4f}")

    return model


def train_skipgram(vocab: Vocabulary, encoded: list, embed_dim: int,
                   window: int, neg_k: int, epochs: int,
                   batch_size: int, device: torch.device) -> SkipgramNEG:
    """Full Skip-gram with NEG training loop. Returns trained model."""
    dataset = SkipgramDataset(encoded, window)

    # Build a DataLoader for (center, positive) pairs
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                         num_workers=0)

    model = SkipgramNEG(vocab.vocab_size, embed_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(f"  SG   | dim={embed_dim} | window={window} | neg={neg_k} | "
          f"{sum(p.numel() for p in model.parameters()):,} trainable params")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for center_ids, pos_ids in tqdm(loader,
                                        desc=f"  Epoch {epoch}/{epochs}",
                                        leave=False):
            center_ids = center_ids.to(device)

            # Sample neg_k negatives per positive; shape: (batch, 1+neg_k)
            neg_list = [
                vocab.sample_negatives(neg_k, {c.item(), p.item()})
                for c, p in zip(center_ids, pos_ids)
            ]
            context_ids = torch.tensor(
                [[pos_ids[i].item()] + neg_list[i] for i in range(len(pos_ids))],
                dtype=torch.long,
            ).to(device)

            optimizer.zero_grad()
            loss = model(center_ids, context_ids)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg = total_loss / len(loader) if loader else float("nan")
        print(f"    Epoch {epoch}: avg loss = {avg:.4f}")

    return model


# ================================================================
# 5. Save / Load embeddings
# ================================================================

def save_embeddings(model, vocab: Vocabulary, path: str):
    """
    Save all word embeddings as a numpy .npy file for fast loading.
    Shape: (vocab_size, embed_dim)
    """
    size = vocab.vocab_size
    dim  = (model.embeddings if hasattr(model, "embeddings") else model.in_embed).embedding_dim
    matrix = np.zeros((size, dim), dtype=np.float32)
    for i in range(size):
        matrix[i] = model.get_embedding(i)
    np.save(path, matrix)
    print(f"  Embeddings saved → {path}  shape={matrix.shape}")


# ================================================================
# 6. Main: run all hyperparameter experiments
# ================================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # Load corpus
    print("\n[STEP 1] Loading corpus …")
    sentences = load_corpus(CORPUS_FILE)
    print(f"  Loaded {len(sentences):,} sentences.")

    # Build vocabulary
    print("\n[STEP 2] Building vocabulary …")
    all_tokens = [w for sent in sentences for w in sent]
    vocab = Vocabulary(all_tokens, min_count=MIN_COUNT)
    print(f"  Vocabulary size: {vocab.vocab_size:,}")
    vocab.save(os.path.join(MODELS_DIR, "vocab.json"))

    # Encode & subsample sentences
    encoded = encode_and_subsample(sentences, vocab)
    print(f"  After encoding + subsampling: {len(encoded):,} sentences, "
          f"{sum(len(s) for s in encoded):,} tokens")

    # ---- Experiment loop ----
    results_table = []  # store (model_type, hparams, final_loss)

    for embed_dim, window, neg_k in HYPERPARAMS:
        print(f"\n{'='*60}")
        print(f"Experiment: embed_dim={embed_dim}, window={window}, neg_k={neg_k}")
        print("=" * 60)

        # --- CBOW ---
        print("\n[CBOW Training]")
        cbow_model = train_cbow(vocab, encoded, embed_dim, window,
                                EPOCHS, BATCH_SIZE, device)
        tag = f"cbow_d{embed_dim}_w{window}"
        torch.save(cbow_model.state_dict(),
                   os.path.join(MODELS_DIR, f"{tag}.pt"))
        save_embeddings(cbow_model, vocab,
                        os.path.join(MODELS_DIR, f"{tag}_embeddings.npy"))

        # --- Skip-gram ---
        print("\n[Skip-gram Training]")
        sg_model = train_skipgram(vocab, encoded, embed_dim, window, neg_k,
                                  EPOCHS, BATCH_SIZE, device)
        tag = f"sg_d{embed_dim}_w{window}_n{neg_k}"
        torch.save(sg_model.state_dict(),
                   os.path.join(MODELS_DIR, f"{tag}.pt"))
        save_embeddings(sg_model, vocab,
                        os.path.join(MODELS_DIR, f"{tag}_embeddings.npy"))

    print("\n[DONE] All experiments complete. Saved models in 'models/'.")
