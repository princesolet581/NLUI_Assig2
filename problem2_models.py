"""
problem2_models.py
==================
CSL 7640 - NLU Assignment 2, Problem 2, Task 1: Model Implementation

Implements THREE character-level name generation models from scratch
using PyTorch:
    1. Vanilla RNN  – basic recurrent network
    2. BLSTM        – Bidirectional Long Short-Term Memory
    3. Attention RNN – Vanilla RNN encoder + dot-product attention decoder

All models share the same character vocabulary and training loop.

Training procedure:
    Input  : character sequence [<SOS>, c1, c2, ..., cn]
    Target : character sequence [c1, c2, ..., cn, <EOS>]
    Loss   : CrossEntropy over per-step character predictions

Usage:
    python problem2_models.py  --train   # train all three models
    python problem2_models.py  --generate  # generate 50 names per model
    python problem2_models.py  --eval    # compute novelty & diversity

Dependencies: torch, numpy, tqdm
"""

import os
import re
import json
import argparse
import random
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter
from tqdm import tqdm

# ------------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ------------------------------------------------------------------
# Paths & Hyper-parameters
# ------------------------------------------------------------------
NAMES_FILE   = "TrainingNames.txt"
MODELS_DIR   = "models"
RESULTS_DIR  = "results"
os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

HIDDEN_SIZE  = 256    # Hidden state dimension for all models
NUM_LAYERS   = 2      # Number of stacked recurrent layers
EMBED_DIM    = 64     # Character embedding dimension
DROPOUT      = 0.3    # Dropout probability (regularization)
LEARNING_RATE = 0.001
EPOCHS       = 100    # Training epochs
BATCH_SIZE   = 32     # Mini-batch size
CLIP_GRAD    = 5.0    # Gradient clipping to prevent exploding gradients
GENERATE_N   = 50     # Names to generate per model for evaluation


# ================================================================
# 1. Character Vocabulary
# ================================================================

class CharVocab:
    """
    Maps individual characters to integer indices.
    Special tokens:
        <PAD> = 0  – padding (for batch variable-length sequences)
        <SOS> = 1  – start-of-sequence
        <EOS> = 2  – end-of-sequence
    """
    PAD, SOS, EOS = 0, 1, 2
    SPECIAL = ["<PAD>", "<SOS>", "<EOS>"]

    def __init__(self, names: list):
        # Collect every unique character in the name list
        chars = sorted(set("".join(names).lower()))
        self.idx2char = self.SPECIAL + chars
        self.char2idx = {c: i for i, c in enumerate(self.idx2char)}
        self.size      = len(self.idx2char)

    def encode(self, name: str) -> list:
        """Convert name string to list of indices (with SOS and EOS)."""
        return ([self.SOS]
                + [self.char2idx.get(c.lower(), self.PAD) for c in name]
                + [self.EOS])

    def decode(self, indices: list) -> str:
        """Convert list of indices back to a name string."""
        chars = []
        for idx in indices:
            if idx == self.EOS:
                break
            if idx not in (self.PAD, self.SOS):
                chars.append(self.idx2char[idx])
        return "".join(chars).capitalize()

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"idx2char": self.idx2char, "char2idx": self.char2idx,
                       "size": self.size}, f)

    @classmethod
    def load(cls, path: str):
        obj = cls.__new__(cls)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        obj.idx2char = data["idx2char"]
        obj.char2idx = data["char2idx"]
        obj.size      = data["size"]
        return obj


# ================================================================
# 2. Dataset
# ================================================================

def load_names(path: str) -> list:
    """Load names from file, one per line. Strip whitespace & empty lines."""
    with open(path, encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]
    # Keep only names that are alphabetic (remove noise)
    names = [n for n in names if re.fullmatch(r"[A-Za-z\s'-]+", n)]
    print(f"[INFO] Loaded {len(names):,} valid names from '{path}'.")
    return names


def make_batches(names: list, vocab: CharVocab, batch_size: int):
    """
    Convert all names to padded input/target tensors for efficient training.
    Input  : [SOS, c1, ..., cn]
    Target : [c1, ..., cn, EOS]
    """
    random.shuffle(names)
    all_encoded = [vocab.encode(n) for n in names]

    batches = []
    for start in range(0, len(all_encoded), batch_size):
        chunk = all_encoded[start : start + batch_size]
        max_len = max(len(seq) for seq in chunk)

        # Pad sequences to the same length with PAD (0)
        inp_seqs = [seq[:-1] + [vocab.PAD] * (max_len - len(seq)) for seq in chunk]
        tgt_seqs = [seq[1:]  + [vocab.PAD] * (max_len - len(seq)) for seq in chunk]

        inp = torch.tensor(inp_seqs, dtype=torch.long)  # (batch, time)
        tgt = torch.tensor(tgt_seqs, dtype=torch.long)  # (batch, time)
        # Lengths = original sequence length – 1 (no SOS in target)
        lengths = torch.tensor([len(seq) - 1 for seq in chunk], dtype=torch.long)
        batches.append((inp, tgt, lengths))
    return batches


# ================================================================
# 3. Model Definitions
# ================================================================

# ---------- 3a. Vanilla RNN ----------

class VanillaRNN(nn.Module):
    """
    Character-level name generator using a stacked Vanilla RNN.

    Architecture:
        Embedding(vocab_size, embed_dim)
        → RNN(embed_dim, hidden_size, num_layers, dropout)
        → Linear(hidden_size, vocab_size)
        → LogSoftmax (applied in loss via CrossEntropyLoss)

    The RNN is trained teacher-forcing style: at each step the true
    previous character (from input) is fed, not the model's prediction.
    Generation uses argmax or temperature sampling.
    """

    def __init__(self, vocab_size: int, embed_dim: int,
                 hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # nn.RNN implements Elman RNN: h_t = tanh(W_ih x_t + W_hh h_{t-1})
        self.rnn   = nn.RNN(
            embed_dim, hidden_size,
            num_layers=num_layers,
            batch_first=True,   # input: (batch, time, features)
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop  = nn.Dropout(dropout)
        self.fc    = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        """
        x      : (batch, time) – character index sequences
        hidden : optional initial hidden state
        Returns: logits (batch, time, vocab_size), new_hidden
        """
        emb = self.drop(self.embed(x))              # (batch, time, embed_dim)
        out, hidden = self.rnn(emb, hidden)         # out: (batch, time, hidden)
        logits = self.fc(self.drop(out))             # (batch, time, vocab_size)
        return logits, hidden

    def init_hidden(self, batch_size: int, device):
        """Zero initial hidden state: (num_layers, batch, hidden)."""
        return torch.zeros(self.num_layers, batch_size, self.hidden_size,
                           device=device)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------- 3b. Bidirectional LSTM ----------

class BLSTM(nn.Module):
    """
    Character-level name generator using a Bidirectional LSTM.

    Architecture:
        Embedding(vocab_size, embed_dim)
        → BiLSTM(embed_dim, hidden_size, num_layers, bidirectional=True)
        → Linear(2*hidden_size, vocab_size)

    Note on bidirectionality for generation:
    A strict bidirectional model cannot be used autoregressively because
    the backward pass requires all future tokens. Here we implement the
    following practical approach:
      - At training   : use full bidirectional processing (teacher-forcing)
      - At generation : use only the forward LSTM (backward hidden is zeros)
    This gives the embedding table and forward pass the benefit of
    bidirectional context during training while allowing step-by-step inference.
    """

    def __init__(self, vocab_size: int, embed_dim: int,
                 hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # bidirectional=True → output size is 2*hidden_size
        self.lstm  = nn.LSTM(
            embed_dim, hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop  = nn.Dropout(dropout)
        # Project back to vocab_size from concatenated fwd+bwd hidden states
        self.fc    = nn.Linear(2 * hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        """
        x      : (batch, time)
        hidden : optional (h_0, c_0) tuple
        Returns: logits (batch, time, vocab_size), new (h, c)
        """
        emb = self.drop(self.embed(x))               # (batch, time, embed_dim)
        out, (h, c) = self.lstm(emb, hidden)         # out: (batch, time, 2*hidden)
        logits = self.fc(self.drop(out))              # (batch, time, vocab_size)
        return logits, (h, c)

    def init_hidden(self, batch_size: int, device):
        """
        Initial zero hidden + cell states.
        Shape: (num_layers * 2, batch, hidden) for bidirectional LSTM.
        """
        h0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size, device=device)
        return (h0, c0)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------- 3c. RNN with Basic Attention ----------

class AttentionRNN(nn.Module):
    """
    Character-level name generator: RNN encoder + dot-product attention decoder.

    Architecture:
        Encoder:
            Embedding(vocab_size, embed_dim)
            → RNN(embed_dim, hidden_size, num_layers)
            Produces all hidden states H = [h_1, …, h_T] (encoder outputs)

        Decoder (one step at a time):
            At each decoding step t:
              1. Query  q = current decoder hidden state h_dec  (hidden_size,)
              2. Keys   K = all encoder outputs H                (T, hidden_size)
              3. Scores e = K @ q                                (T,)
              4. Weights α = softmax(e)                          (T,)
              5. Context c = α ᵀ H                              (hidden_size,)
              6. Combined = tanh(W_c [c; out_dec])               (hidden_size,)
              7. Logits  = fc(Combined)                          (vocab_size,)

    For training efficiency we run the encoder forward pass once on the
    full input sequence, then attend over all encoder hidden states at each
    decoder step. This is equivalent to a seq2seq style attention but
    applied within a single sequence (auto-regressive with attention).
    """

    def __init__(self, vocab_size: int, embed_dim: int,
                 hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        # Shared embedding (encoder & decoder use same character space)
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.drop  = nn.Dropout(dropout)

        # Encoder RNN: encodes the input context
        self.encoder = nn.RNN(
            embed_dim, hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Decoder RNN: generates one token at a time
        self.decoder = nn.RNN(
            embed_dim + hidden_size,   # input = char_embed concat context_vector
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Attention combination layer: combine context + decoder output
        self.attn_combine = nn.Linear(2 * hidden_size, hidden_size)

        # Final projection to vocabulary
        self.fc = nn.Linear(hidden_size, vocab_size)

    def encode(self, x, hidden=None):
        """
        Run encoder over the full input sequence.
        Returns:
            enc_outputs : (batch, time, hidden_size) – all encoder states
            hidden      : (num_layers, batch, hidden_size) – last state
        """
        emb = self.drop(self.embed(x))
        enc_outputs, hidden = self.encoder(emb, hidden)
        return enc_outputs, hidden

    def attend(self, dec_out: torch.Tensor,
               enc_outputs: torch.Tensor) -> torch.Tensor:
        """
        Dot-product (Luong general) attention.
        dec_out     : (batch, 1, hidden_size)  – current decoder output
        enc_outputs : (batch, T, hidden_size)  – all encoder outputs
        Returns: context vector (batch, 1, hidden_size)
        """
        # Score = dec_out · enc_outputs^T per timestep
        # (batch, 1, hidden) @ (batch, hidden, T) → (batch, 1, T)
        scores = torch.bmm(dec_out, enc_outputs.transpose(1, 2))
        weights = torch.softmax(scores, dim=-1)           # (batch, 1, T)
        # Weighted sum over encoder outputs
        context = torch.bmm(weights, enc_outputs)         # (batch, 1, hidden)
        return context

    def decode_step(self, x_step: torch.Tensor,
                    dec_hidden: torch.Tensor,
                    enc_outputs: torch.Tensor):
        """
        One decoder step.
        x_step     : (batch, 1) – input character index
        dec_hidden : (num_layers, batch, hidden)
        enc_outputs: (batch, T, hidden)
        Returns: logits (batch, vocab_size), new dec_hidden
        """
        emb = self.drop(self.embed(x_step))       # (batch, 1, embed_dim)

        # Use last layer of decoder hidden state as query
        query = dec_hidden[-1].unsqueeze(1)        # (batch, 1, hidden)
        context = self.attend(query, enc_outputs)  # (batch, 1, hidden)

        # Concatenate embedding and context before feeding decoder
        rnn_input = torch.cat([emb, context], dim=-1)  # (batch, 1, embed+hidden)
        dec_out, dec_hidden = self.decoder(rnn_input, dec_hidden)
        # (batch, 1, hidden), (num_layers, batch, hidden)

        # Combine decoder output with context for richer representation
        combined = torch.tanh(
            self.attn_combine(torch.cat([dec_out, context], dim=-1))
        )  # (batch, 1, hidden)

        logits = self.fc(combined.squeeze(1))      # (batch, vocab_size)
        return logits, dec_hidden

    def forward(self, x, hidden=None):
        """
        Full forward pass used during training (teacher-forcing).
        x      : (batch, time) – input character sequences
        Returns: logits (batch, time, vocab_size), final hidden
        """
        enc_outputs, enc_hidden = self.encode(x, hidden)
        dec_hidden = enc_hidden   # initialise decoder with encoder's final state

        batch, seq_len = x.size()
        all_logits = []

        for t in range(seq_len):
            x_step = x[:, t].unsqueeze(1)           # (batch, 1)
            logits, dec_hidden = self.decode_step(x_step, dec_hidden, enc_outputs)
            all_logits.append(logits.unsqueeze(1))  # (batch, 1, vocab_size)

        logits_seq = torch.cat(all_logits, dim=1)   # (batch, time, vocab_size)
        return logits_seq, dec_hidden

    def init_hidden(self, batch_size: int, device):
        return torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ================================================================
# 4. Training Loop (shared for all models)
# ================================================================

def train_model(model, batches: list, vocab: CharVocab,
                epochs: int, lr: float, clip: float,
                device: torch.device, model_name: str) -> list:
    """
    Generic training loop for any of the three model types.
    Uses teacher-forcing and CrossEntropyLoss (ignoring PAD tokens).
    Returns list of (epoch, avg_loss) tuples.
    """
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # Scheduler: decay LR by 0.5 every 20 epochs
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    # Ignore PAD (index 0) in loss computation
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.PAD)

    print(f"\n[TRAINING] {model_name}  "
          f"({model.count_params():,} trainable parameters)")
    print(f"  Hidden={model.hidden_size} | Layers={model.num_layers} "
          f"| Embed={EMBED_DIM} | LR={lr} | Epochs={epochs}")

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        random.shuffle(batches)  # shuffle batch order each epoch

        for inp, tgt, lengths in batches:
            inp = inp.to(device)
            tgt = tgt.to(device)

            optimizer.zero_grad()

            # Hidden state initialised fresh each batch (stateless training)
            if isinstance(model, BLSTM):
                hidden = model.init_hidden(inp.size(0), device)
            else:
                hidden = model.init_hidden(inp.size(0), device)

            # Forward pass → (batch, time, vocab_size)
            logits, _ = model(inp, hidden)

            # Reshape for CrossEntropyLoss: (batch*time, vocab_size) vs (batch*time,)
            loss = criterion(
                logits.reshape(-1, vocab.size),
                tgt.reshape(-1),
            )
            loss.backward()
            # Clip gradients to prevent exploding gradients
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(batches)
        scheduler.step()
        history.append((epoch, avg_loss))

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} | loss={avg_loss:.4f} "
                  f"| lr={scheduler.get_last_lr()[0]:.5f}")

    return history


# ================================================================
# 5. Generation / Sampling
# ================================================================

def generate_name(model, vocab: CharVocab, device: torch.device,
                  max_len: int = 20, temperature: float = 0.8) -> str:
    """
    Auto-regressively generate one name using temperature sampling.
    Temperature < 1.0 → more peaked (conservative) distribution,
    higher temperature → more diverse / creative names.
    """
    model.eval()
    with torch.no_grad():
        x = torch.tensor([[vocab.SOS]], dtype=torch.long, device=device)

        if isinstance(model, BLSTM):
            # For generation use only the forward direction (first half)
            # Forward LSTM states: indices [0::2]
            h0 = torch.zeros(model.num_layers * 2, 1, model.hidden_size, device=device)
            c0 = torch.zeros(model.num_layers * 2, 1, model.hidden_size, device=device)
            hidden = (h0, c0)
        else:
            hidden = model.init_hidden(1, device)

        generated = []

        for _ in range(max_len):
            if isinstance(model, AttentionRNN):
                # AttentionRNN needs encoder outputs; feed only current char
                enc_out, enc_h = model.encode(x, None if not generated
                                              else hidden)
                dec_h = enc_h if not generated else hidden
                logits, hidden = model.decode_step(x, dec_h, enc_out)
                logits = logits.squeeze(0)  # (vocab_size,)
            else:
                logits, hidden = model(x, hidden)
                logits = logits.squeeze(0).squeeze(0)  # (vocab_size,)

            # Temperature scaling and multinomial sampling
            probs = torch.softmax(logits / temperature, dim=-1)
            # Suppress special tokens during generation
            probs[vocab.PAD] = 0.0
            probs[vocab.SOS] = 0.0
            probs = probs / probs.sum()

            next_char = torch.multinomial(probs, 1).item()

            if next_char == vocab.EOS:
                break
            generated.append(next_char)
            x = torch.tensor([[next_char]], dtype=torch.long, device=device)

    return vocab.decode(generated)


def generate_names(model, vocab: CharVocab, device: torch.device,
                   n: int = 50, temperature: float = 0.8) -> list:
    """Generate n names from the trained model."""
    names = []
    while len(names) < n:
        name = generate_name(model, vocab, device, temperature=temperature)
        if len(name) >= 2:  # filter very-short noise
            names.append(name)
    return names


# ================================================================
# 6. Evaluation Metrics
# ================================================================

def novelty_rate(generated: list, training: list) -> float:
    """
    Novelty Rate = fraction of generated names NOT in training set.
    A higher rate means the model generates genuinely new names.
    """
    train_set = set(n.lower() for n in training)
    novel = sum(1 for n in generated if n.lower() not in train_set)
    return novel / len(generated) if generated else 0.0


def diversity(generated: list) -> float:
    """
    Diversity = unique generated names / total generated names.
    A score of 1.0 means every generated name is unique.
    """
    return len(set(n.lower() for n in generated)) / len(generated) if generated else 0.0


def evaluate_all(results: dict, training_names: list):
    """Print a formatted evaluation table for all models."""
    print("\n" + "=" * 60)
    print("QUANTITATIVE EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  {'Model':<22} {'Novelty Rate':>14} {'Diversity':>12}")
    print("  " + "-" * 50)
    for name, gen_names in results.items():
        nr = novelty_rate(gen_names, training_names)
        dv = diversity(gen_names)
        print(f"  {name:<22} {nr:>13.1%} {dv:>11.1%}")
    print("=" * 60)


# ================================================================
# 7. Main – trains all models, generates names, evaluates
# ================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train and evaluate character-level name generation models")
    parser.add_argument("--train",    action="store_true", help="Train all models")
    parser.add_argument("--generate", action="store_true", help="Generate names")
    parser.add_argument("--eval",     action="store_true", help="Evaluate metrics")
    parser.add_argument("--all",      action="store_true", help="Run everything")
    args = parser.parse_args()

    if not any([args.train, args.generate, args.eval, args.all]):
        # Default: run everything
        args.all = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # ---- Load data ----
    training_names = load_names(NAMES_FILE)
    vocab = CharVocab(training_names)
    vocab.save(os.path.join(MODELS_DIR, "char_vocab.json"))
    print(f"[INFO] Vocabulary: {vocab.size} characters: "
          f"{''.join(vocab.idx2char[3:])}")

    # Create mini-batches
    batches = make_batches(training_names, vocab, BATCH_SIZE)

    # Model registry (model_name → model instance)
    models_cfg = {
        "VanillaRNN": VanillaRNN(
            vocab.size, EMBED_DIM, HIDDEN_SIZE, NUM_LAYERS, DROPOUT),
        "BLSTM":      BLSTM(
            vocab.size, EMBED_DIM, HIDDEN_SIZE, NUM_LAYERS, DROPOUT),
        "AttentionRNN": AttentionRNN(
            vocab.size, EMBED_DIM, HIDDEN_SIZE, NUM_LAYERS, DROPOUT),
    }

    # Print model summaries
    print("\n[INFO] Model architecture summary:")
    for name, model in models_cfg.items():
        print(f"  {name:<22}: {model.count_params():>8,} trainable parameters")

    # ---- Train ----
    if args.train or args.all:
        all_history = {}
        for mname, model in models_cfg.items():
            history = train_model(
                model, batches, vocab,
                epochs=EPOCHS, lr=LEARNING_RATE, clip=CLIP_GRAD,
                device=device, model_name=mname,
            )
            all_history[mname] = history
            # Save model checkpoint
            ckpt_path = os.path.join(MODELS_DIR, f"{mname.lower()}_ckpt.pt")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  Checkpoint saved → {ckpt_path}")

        # Save training loss history
        hist_path = os.path.join(RESULTS_DIR, "training_history.json")
        with open(hist_path, "w") as f:
            json.dump(all_history, f, indent=2)
        print(f"\n[INFO] Training history → {hist_path}")

    else:
        # Load from checkpoints if not training
        print("\n[INFO] Loading model checkpoints …")
        for mname, model in models_cfg.items():
            ckpt = os.path.join(MODELS_DIR, f"{mname.lower()}_ckpt.pt")
            if os.path.exists(ckpt):
                model.load_state_dict(torch.load(ckpt, map_location=device))
                model.to(device)
                print(f"  Loaded: {ckpt}")
            else:
                print(f"  [WARNING] Checkpoint not found for {mname}. Train first.")

    # ---- Generate ----
    gen_results = {}
    if args.generate or args.all:
        print("\n[INFO] Generating names …")
        for mname, model in models_cfg.items():
            model.to(device)
            names = generate_names(model, vocab, device, n=GENERATE_N)
            gen_results[mname] = names
            print(f"\n  [{mname}] Generated {len(names)} names:")
            for i, n in enumerate(names, 1):
                print(f"    {i:3d}. {n}")

        # Save generated names
        gen_path = os.path.join(RESULTS_DIR, "generated_names.json")
        with open(gen_path, "w", encoding="utf-8") as f:
            json.dump(gen_results, f, indent=2, ensure_ascii=False)
        print(f"\n[INFO] Generated names saved → {gen_path}")

    # ---- Evaluate ----
    if args.eval or args.all:
        if not gen_results:
            # Load from file if generate wasn't run this session
            gen_path = os.path.join(RESULTS_DIR, "generated_names.json")
            if os.path.exists(gen_path):
                with open(gen_path, encoding="utf-8") as f:
                    gen_results = json.load(f)
            else:
                print("[ERROR] No generated names found. Run with --generate first.")
                raise SystemExit(1)

        evaluate_all(gen_results, training_names)

        # Also save metrics to JSON
        metrics = {}
        for mname, gen_names in gen_results.items():
            metrics[mname] = {
                "novelty_rate": round(novelty_rate(gen_names, training_names), 4),
                "diversity":    round(diversity(gen_names), 4),
                "generated_count": len(gen_names),
            }
        metrics_path = os.path.join(RESULTS_DIR, "evaluation_metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"[INFO] Metrics saved → {metrics_path}")

    print("\n[DONE]")
