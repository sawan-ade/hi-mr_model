"""
tokenizers/sp_tokenizer.py
==========================
SentencePiece (BPE/Unigram) tokenizer wrapper for Hindi–Marathi MT.

Why SentencePiece over HuggingFace tokenizers?
-----------------------------------------------
1. Language-agnostic: no pre-tokenisation assumptions (no whitespace splits
   before BPE, unlike the GPT-2 tokenizer).  Critical for Devanagari where
   postpositions are sometimes written attached to nouns.
2. `sentencepiece` is a single compiled binary — no extra dependencies.
3. Easy shared vocabulary: train on concatenated src+tgt → a single .model file
   works for both languages (embeddings can be shared in the model).

Vocabulary size choice
----------------------
16k  → fast convergence, higher OOV on rare Marathi morphological forms
32k  → lower OOV, slower convergence, more embedding parameters
Recommendation: start with 16k, scale up if OOV > 5% on validation set.
"""

from __future__ import annotations

import os
import io
import random
from typing import List, Optional, Tuple, Union

import sentencepiece as spm


# ──────────────────────────────────────────────────────────────────────────────
# Trainer
# ──────────────────────────────────────────────────────────────────────────────

def train_sentencepiece(
    sentences: List[str],
    model_prefix: str,
    vocab_size: int = 16_000,
    model_type: str = "bpe",
    character_coverage: float = 0.9995,
    pad_id: int = 0,
    unk_id: int = 1,
    bos_id: int = 2,
    eos_id: int = -1,          # -1 = disable built-in EOS (we add manually)
    user_defined_symbols: Optional[List[str]] = None,
    num_threads: int = 4,
    max_sentence_length: int = 4096,
    shuffle_input_sentence: bool = True,
    input_sentence_size: int = 0,   # 0 = use all; set e.g. 5_000_000 to cap
    seed_sentencepiece_random: int = 42,
) -> None:
    """
    Train a SentencePiece model from an in-memory list of sentences.

    Parameters
    ----------
    sentences          : All training sentences (concatenation of src + tgt
                         for a shared vocabulary)
    model_prefix       : Output files will be <model_prefix>.model and .vocab
    vocab_size         : Number of subword pieces
    model_type         : "bpe" or "unigram" (unigram is faster but slightly worse)
    character_coverage : 1.0 = include every unicode char; 0.9995 is safe for
                         Devanagari (omits extremely rare combining marks)
    input_sentence_size: Cap training corpus size (useful for huge corpora)

    Memory note
    -----------
    SentencePiece loads ALL training sentences into C++ memory during training.
    If RAM is tight:
      - Set input_sentence_size=1_000_000 (sub-sample 1M lines)
      - Or stream to a temp file and use TrainFromFile instead
    """
    if user_defined_symbols is None:
        user_defined_symbols = []

    # Build training argument string (SentencePiece uses a flag-style API)
    train_kwargs = dict(
        sentence_iterator=iter(sentences),
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
        pad_id=pad_id,
        unk_id=unk_id,
        bos_id=bos_id,
        eos_id=eos_id,
        user_defined_symbols=user_defined_symbols,
        num_threads=num_threads,
        max_sentence_length=max_sentence_length,
        shuffle_input_sentence=shuffle_input_sentence,
        seed_sentencepiece_random=seed_sentencepiece_random,
    )
    if input_sentence_size > 0:
        train_kwargs["input_sentence_size"] = input_sentence_size
        train_kwargs["shuffle_input_sentence"] = True

    print(f"Training SentencePiece ({model_type}, vocab={vocab_size}) …")
    spm.SentencePieceTrainer.Train(**train_kwargs)
    print(f"  Saved: {model_prefix}.model / {model_prefix}.vocab")


def train_from_files(
    src_path: str,
    tgt_path: str,
    model_prefix: str,
    vocab_size: int = 16_000,
    model_type: str = "bpe",
    **kwargs,
) -> None:
    """
    Convenience: read two parallel files and train a shared BPE model.

    The two files are concatenated at the sentence level before training,
    ensuring both Hindi and Marathi morphemes are covered in the vocabulary.
    """
    sentences: List[str] = []
    for path in (src_path, tgt_path):
        with open(path, "r", encoding="utf-8") as f:
            sentences.extend(line.strip() for line in f if line.strip())

    train_sentencepiece(
        sentences=sentences,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        **kwargs,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Tokenizer wrapper
# ──────────────────────────────────────────────────────────────────────────────

class SPTokenizer:
    """
    Wrapper around sentencepiece.SentencePieceProcessor.

    Provides a clean, typed interface compatible with what our model code expects:
      encode(text)  → List[int]   (adds BOS/EOS)
      decode(ids)   → str
      batch_encode  → List[List[int]]
    """

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<s>"
    EOS_TOKEN = "</s>"

    def __init__(self, model_path: str) -> None:
        """
        Load a trained SentencePiece model.

        Parameters
        ----------
        model_path : Path to the .model file (e.g. "/content/adivaani/tokenizers/shared.model")
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"SentencePiece model not found: {model_path}")

        self._sp = spm.SentencePieceProcessor()
        self._sp.Load(model_path)
        self.model_path = model_path

        # Cache special token IDs — called thousands of times per batch
        self.pad_id = self._sp.PieceToId(self.PAD_TOKEN)
        self.unk_id = self._sp.PieceToId(self.UNK_TOKEN)
        self.bos_id = self._sp.PieceToId(self.BOS_TOKEN)
        # EOS may be </s> or we may have disabled it; handle gracefully
        _eos = self._sp.PieceToId(self.EOS_TOKEN)
        self.eos_id = _eos if _eos != self.unk_id else self._sp.vocab_size() - 1

        self.vocab_size = self._sp.vocab_size()

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
        max_len: Optional[int] = None,
    ) -> List[int]:
        """
        Encode a single sentence to token IDs.

        BOS + subword_ids + EOS is the expected format for seq2seq:
          - BOS triggers the decoder at step 0
          - EOS signals the model to stop generating

        max_len: truncate BEFORE adding special tokens so the sequence
                 (including BOS/EOS) always fits within max_len+2.
        """
        ids: List[int] = self._sp.EncodeAsIds(text)

        if max_len is not None:
            ids = ids[:max_len]

        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]

        return ids

    def encode_as_pieces(self, text: str) -> List[str]:
        """Encode text to subword pieces (for debugging/visualisation)."""
        return self._sp.EncodeAsPieces(text)

    def batch_encode(
        self,
        texts: List[str],
        add_bos: bool = True,
        add_eos: bool = True,
        max_len: Optional[int] = None,
    ) -> List[List[int]]:
        """Encode a batch of sentences. Returns ragged list (before padding)."""
        return [self.encode(t, add_bos, add_eos, max_len) for t in texts]

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        """
        Decode token IDs back to text.

        skip_special=True removes BOS/EOS/PAD from the output.
        This is what you pass to sacrebleu for BLEU computation.
        """
        if skip_special:
            special_ids = {self.pad_id, self.bos_id, self.eos_id}
            ids = [i for i in ids if i not in special_ids]
        return self._sp.DecodeIds(ids)

    def batch_decode(self, batch_ids: List[List[int]], **kwargs) -> List[str]:
        return [self.decode(ids, **kwargs) for ids in batch_ids]

    # ------------------------------------------------------------------
    # Vocabulary utilities
    # ------------------------------------------------------------------

    def id_to_piece(self, idx: int) -> str:
        return self._sp.IdToPiece(idx)

    def piece_to_id(self, piece: str) -> int:
        return self._sp.PieceToId(piece)

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return (f"SPTokenizer(vocab_size={self.vocab_size}, "
                f"model='{os.path.basename(self.model_path)}')")

    # ------------------------------------------------------------------
    # OOV analysis helper
    # ------------------------------------------------------------------

    def oov_rate(self, texts: List[str]) -> float:
        """
        Compute out-of-vocabulary rate (fraction of UNK pieces) over a list of texts.

        A high OOV rate (>5%) on validation data indicates vocabulary is too small
        OR the test distribution differs significantly from training data.
        """
        total = unk_count = 0
        for text in texts:
            pieces = self.encode_as_pieces(text)
            total += len(pieces)
            unk_count += sum(1 for p in pieces if p == self.UNK_TOKEN)
        return unk_count / max(total, 1)


# ──────────────────────────────────────────────────────────────────────────────
# Padding / collation utilities
# ──────────────────────────────────────────────────────────────────────────────

def pad_sequence(
    ids: List[int],
    max_len: int,
    pad_id: int,
) -> List[int]:
    """Pad or truncate a single sequence to `max_len`."""
    if len(ids) >= max_len:
        return ids[:max_len]
    return ids + [pad_id] * (max_len - len(ids))


def collate_batch(
    batch_ids: List[List[int]],
    pad_id: int,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    Dynamic padding: pad all sequences in a batch to the length of the longest.

    Why dynamic padding?
    --------------------
    Static padding to a fixed max_len (e.g. 128) wastes computation on short batches.
    Dynamic padding pads only to the longest sentence in the current batch,
    which typically saves 20-40% of padding tokens → faster forward pass.

    Returns
    -------
    padded  : LongTensor of shape (batch, max_batch_len)
    lengths : LongTensor of shape (batch,) — needed for PackedSequence in LSTM
    """
    import torch
    lengths = torch.tensor([len(ids) for ids in batch_ids], dtype=torch.long)
    max_len = int(lengths.max().item())

    padded = torch.full(
        (len(batch_ids), max_len), fill_value=pad_id, dtype=torch.long
    )
    for i, ids in enumerate(batch_ids):
        padded[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)

    return padded, lengths
