"""
configs/config.py
=================
Centralised configuration dataclasses for the entire AdiVaani project.

Design rationale
----------------
Using frozen dataclasses + explicit typing means:
  - All hyperparameters live in ONE place (easy to sweep)
  - Experiments are self-documenting (dump config to JSON next to checkpoints)
  - No "magic numbers" scattered across 7 notebooks
  - Colab / Kaggle-friendly: no external config files required
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple
import json
import os


# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class PathConfig:
    """All filesystem paths. Works on Colab (/content) and Kaggle (/kaggle)."""

    # Raw data – placed here by the dataset download cell
    train_src: str = "/content/train.hi"
    train_tgt: str = "/content/train.mr"
    val_src:   str = "/content/val.hi"
    val_tgt:   str = "/content/val.mr"
    test_src:  str = "/content/test.hi"
    test_tgt:  str = "/content/test.mr"

    # Derived artefacts
    base_dir:       str = "/content/adivaani"
    checkpoints:    str = "/content/adivaani/checkpoints"
    plots:          str = "/content/adivaani/plots"
    logs:           str = "/content/adivaani/logs"
    reports:        str = "/content/adivaani/reports"
    tokenizer_dir:  str = "/content/adivaani/tokenizers"

    def __post_init__(self) -> None:
        """Create all output directories on instantiation."""
        for attr in ("base_dir", "checkpoints", "plots", "logs",
                     "reports", "tokenizer_dir"):
            os.makedirs(getattr(self, attr), exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# Data / Preprocessing
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class DataConfig:
    """Parameters that control dataset cleaning and splitting."""

    # Sentence-length window (in whitespace tokens) used during cleaning.
    # Very short sentences carry no translation signal; very long ones blow VRAM.
    min_len: int = 3
    max_len: int = 100

    # Split proportions (must sum to 1.0)
    train_ratio: float = 0.90
    val_ratio:   float = 0.05
    test_ratio:  float = 0.05

    # Deduplication: remove exact-duplicate (src, tgt) pairs before splitting
    deduplicate: bool = True

    # Reproducibility seed for the train/val/test shuffle
    seed: int = 42


# ──────────────────────────────────────────────────────────────────────────────
# Tokenizer
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TokenizerConfig:
    """
    Tokenizer configuration.

    Why SentencePiece (BPE/Unigram)?
    ---------------------------------
    Hindi and Marathi share the Devanagari script and ~40-50% cognate vocabulary.
    A *shared* BPE vocabulary of ~16k-32k pieces:
      - Reduces OOV rates drastically compared to whitespace tokenisation
      - Allows weight sharing in embedding matrices (fewer parameters)
      - Handles morphological richness (postpositions glued to nouns)
    """

    vocab_size: int        = 16_000   # Shared vocab; tune up to 32k if RAM allows
    model_type: str        = "bpe"    # "bpe" | "unigram" | "char" | "word"
    pad_token: str         = "<pad>"
    unk_token: str         = "<unk>"
    bos_token: str         = "<s>"
    eos_token: str         = "</s>"
    character_coverage: float = 0.9995  # 0.9999 for Latin; 0.9995 works for Devanagari
    num_threads: int       = 4          # SentencePiece training threads
    shared_vocab: bool     = True       # Single model for both languages

    # Special token IDs (filled after training)
    pad_id: int = 0
    unk_id: int = 1
    bos_id: int = 2
    eos_id: int = 3


# ──────────────────────────────────────────────────────────────────────────────
# Seq2Seq (Part I)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Seq2SeqConfig:
    """
    Configuration for the LSTM encoder-decoder (Notebook 02 & 03).

    Key design decisions
    --------------------
    embed_dim=256      : Small enough for Colab T4 (16GB VRAM), meaningful for Devanagari
    hidden_dim=512     : Bahdanau attention aligns (2×512) encoder states → expressive
    num_layers=2       : Depth helps capture long-range dependencies; 3+ risks gradient issues
    dropout=0.3        : High due to small corpus; prevents over-fitting fast
    teacher_forcing_ratio=0.5 : Scheduled from 1.0→0.3 over training (see trainer.py)
    beam_width=4       : Quality/speed trade-off; 4-5 is standard for low-resource MT
    """

    # Embedding
    embed_dim:       int   = 256
    embed_dropout:   float = 0.1

    # Encoder LSTM
    enc_hidden_dim:  int   = 512
    enc_num_layers:  int   = 2
    enc_dropout:     float = 0.3
    enc_bidirectional: bool = True   # Bidirectional → richer context for attention

    # Decoder LSTM
    dec_hidden_dim:  int   = 512
    dec_num_layers:  int   = 2
    dec_dropout:     float = 0.3

    # Attention
    attn_dim:        int   = 256     # Projection dim inside Bahdanau attention

    # Decoding
    teacher_forcing_ratio: float = 1.0   # Annealed during training
    beam_width:            int   = 4
    max_decode_len:        int   = 128
    length_penalty:        float = 0.6   # Wu et al. length normalisation for beam search

    # Training
    label_smoothing: float = 0.1   # Soft targets reduce over-confidence
    grad_clip:       float = 1.0   # Essential: LSTMs are prone to gradient explosion
    batch_size:      int   = 64
    num_epochs:      int   = 30
    lr:              float = 3e-4
    weight_decay:    float = 1e-5
    warmup_steps:    int   = 1000
    fp16:            bool  = True   # AMP mixed-precision; ~2× speed on T4/A100

    # Vocab (filled after tokeniser training)
    src_vocab_size:  int   = 16_000
    tgt_vocab_size:  int   = 16_000

    # Shared embedding matrix?
    shared_embeddings: bool = True  # Works well when src+tgt share Devanagari script


# ──────────────────────────────────────────────────────────────────────────────
# Transformer Blocks (Part II)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TransformerConfig:
    """
    Configuration for the from-scratch Transformer components (Notebooks 05-07).

    BERT-like encoder  ≈ 110M params
    GPT-2 style decoder ≈ 124M params

    Parameter count arithmetic
    ---------------------------
    BERT ~110M:
      embed(32k × 768) + 12 × (QKV: 768×3×64×12, FFN: 768×3072×2, norms) ≈ 110M

    GPT-2 ~124M:
      embed(50257 × 768) + 12 × same block ≈ 124M
      (larger due to positional embedding matrix in original GPT-2; we use RoPE, no PE matrix)

    GQA rationale
    -------------
    Standard MHA: num_heads Q, K, V heads → 3×H×d_model parameters per layer
    GQA (num_kv_heads=2): only 2 K,V heads shared across 12 Q heads
      → VRAM for KV cache: 2/12 of MHA → critical for inference throughput

    RoPE rationale
    --------------
    Sinusoidal PE adds a fixed positional bias to the embedding.
    RoPE rotates the *query* and *key* vectors by angle proportional to position.
    Effect: relative position enters the dot-product directly; extrapolation beyond
    training length works much better than sinusoidal PE (Su et al., 2021).
    """

    # Shared dims
    d_model:      int  = 768
    num_heads:    int  = 12     # Q heads (GQA numerator)
    num_kv_heads: int  = 2      # K,V heads (GQA denominator) — reduces KV cache by 6×
    d_ff:         int  = 3072   # FFN hidden dim (4 × d_model is standard)
    num_layers:   int  = 12
    max_seq_len:  int  = 512
    dropout:      float = 0.1
    vocab_size:   int  = 32_000  # Larger for pretrain (covers both Hindi + Marathi)

    # RoPE
    rope_base:    int  = 10_000  # θ base; 10k → good up to ~2k tokens; 500k for long ctx

    # SwiGLU gate dimension
    swiglu_multiple_of: int = 256  # d_ff rounded to multiple of this for efficiency

    # Training
    batch_size:         int   = 16    # Per-GPU (use grad_accum for effective larger batch)
    grad_accum_steps:   int   = 4     # Effective batch = 16×4=64
    num_epochs:         int   = 10
    lr:                 float = 6e-4  # Typical for BERT-scale from scratch
    weight_decay:       float = 0.1
    warmup_ratio:       float = 0.06  # 6% of total steps for linear warmup
    fp16:               bool  = True
    grad_clip:          float = 1.0
    mlm_probability:    float = 0.15  # Standard BERT masking rate


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class EvalConfig:
    """Metric computation settings."""
    bleu_tokenize:   str = "char"   # sacrebleu char-level for morphologically rich langs
    chrf_beta:       float = 2.0    # chrF++ (β=2 weights recall more than precision)
    chrf_word_order: int   = 2      # chrF++ word n-gram order
    beam_width:      int   = 4
    max_decode_len:  int   = 128


# ──────────────────────────────────────────────────────────────────────────────
# Master config
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class MasterConfig:
    """Single object passed around the entire project."""
    paths:       PathConfig       = field(default_factory=PathConfig)
    data:        DataConfig       = field(default_factory=DataConfig)
    tokenizer:   TokenizerConfig  = field(default_factory=TokenizerConfig)
    seq2seq:     Seq2SeqConfig    = field(default_factory=Seq2SeqConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    eval:        EvalConfig       = field(default_factory=EvalConfig)

    def to_json(self, path: str) -> None:
        """Serialise config to JSON for reproducibility logging."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, path: str) -> "MasterConfig":
        """Restore config from a saved JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        cfg = cls()
        cfg.paths       = PathConfig(**d["paths"])
        cfg.data        = DataConfig(**d["data"])
        cfg.tokenizer   = TokenizerConfig(**d["tokenizer"])
        cfg.seq2seq     = Seq2SeqConfig(**d["seq2seq"])
        cfg.transformer = TransformerConfig(**d["transformer"])
        cfg.eval        = EvalConfig(**d["eval"])
        return cfg


# Quick test
if __name__ == "__main__":
    cfg = MasterConfig()
    print("PathConfig OK")
    print(f"  vocab_size={cfg.tokenizer.vocab_size}")
    print(f"  d_model={cfg.transformer.d_model}")
    print(f"  num_kv_heads={cfg.transformer.num_kv_heads}")
