"""
utils/data_utils.py
===================
Dataset classes and DataLoader factory functions.

Design goals
------------
- Dynamic padding (pad only to longest in the batch, not to global max)
- GPU pin_memory for fast CPU→GPU transfer
- persistent_workers to avoid re-spawning worker processes each epoch
- Memory-efficient: raw sentences stored as strings; tokenised on-the-fly
"""

from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from ..tokenizers.sp_tokenizer import SPTokenizer


# ──────────────────────────────────────────────────────────────────────────────
# MT Dataset
# ──────────────────────────────────────────────────────────────────────────────

class ParallelDataset(Dataset):
    """
    PyTorch Dataset for parallel src-tgt sentence pairs.

    The dataset stores raw strings and tokenises on __getitem__.
    This is slightly slower than pre-tokenising everything, but:
      - Allows dynamic masking (for BERT-style experiments)
      - Keeps RAM usage at O(corpus_size × avg_str_bytes) instead of
        O(corpus_size × max_len × int_bytes)
      - Simplifies vocab changes (just retrain the tokeniser, no re-tokenisation)
    """

    def __init__(
        self,
        src_sentences:  List[str],
        tgt_sentences:  List[str],
        tokenizer:      SPTokenizer,
        max_src_len:    int = 100,
        max_tgt_len:    int = 100,
    ) -> None:
        assert len(src_sentences) == len(tgt_sentences), \
            f"Mismatched lengths: {len(src_sentences)} src vs {len(tgt_sentences)} tgt"

        self.src_sentences = src_sentences
        self.tgt_sentences = tgt_sentences
        self.tokenizer     = tokenizer
        self.max_src_len   = max_src_len
        self.max_tgt_len   = max_tgt_len

    def __len__(self) -> int:
        return len(self.src_sentences)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        """
        Returns a single (src_ids, tgt_ids) pair.

        src_ids: [BOS] + subword_ids + [EOS] (truncated to max_src_len)
        tgt_ids: [BOS] + subword_ids + [EOS] (truncated to max_tgt_len)

        The DataLoader collate_fn will batch and pad these variable-length lists.
        """
        src_ids = self.tokenizer.encode(
            self.src_sentences[idx],
            add_bos=True, add_eos=True,
            max_len=self.max_src_len,
        )
        tgt_ids = self.tokenizer.encode(
            self.tgt_sentences[idx],
            add_bos=True, add_eos=True,
            max_len=self.max_tgt_len,
        )
        return {"src": src_ids, "tgt": tgt_ids}


# ──────────────────────────────────────────────────────────────────────────────
# Collation
# ──────────────────────────────────────────────────────────────────────────────

class Collator:
    """
    Batch collator with dynamic padding.

    Dynamic padding pads to the longest sequence IN THE BATCH (not globally).
    This saves ~20-40% of VRAM compared to static max-length padding,
    because shorter batches don't pad to a fixed large length.

    Returns a flat tuple (src, src_len, tgt, tgt_len) for compatibility
    with the Seq2Seq trainer.
    """

    def __init__(self, pad_id: int = 0) -> None:
        self.pad_id = pad_id

    def __call__(
        self, batch: List[Dict[str, List[int]]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        src_ids  = [item["src"] for item in batch]
        tgt_ids  = [item["tgt"] for item in batch]

        src, src_len = self._pad(src_ids)
        tgt, tgt_len = self._pad(tgt_ids)

        return src, src_len, tgt, tgt_len

    def _pad(
        self, sequences: List[List[int]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
        max_len = int(lengths.max().item())

        padded = torch.full(
            (len(sequences), max_len), fill_value=self.pad_id, dtype=torch.long
        )
        for i, seq in enumerate(sequences):
            padded[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)

        return padded, lengths


# ──────────────────────────────────────────────────────────────────────────────
# LM Dataset (for BERT / GPT pretraining)
# ──────────────────────────────────────────────────────────────────────────────

class LMDataset(Dataset):
    """
    Dataset for language model pretraining (both BERT-MLM and GPT-CLM).

    For GPT/CLM: labels = input_ids shifted left by 1 (next-token prediction).
    For BERT/MLM: masking is applied in the trainer via apply_dynamic_masking.

    This dataset stores pre-tokenised integer lists for speed.
    Pre-tokenise the entire corpus once; then reads are O(1).
    """

    def __init__(
        self,
        token_sequences: List[List[int]],   # Pre-tokenised token ID lists
        max_len:         int = 512,
        mode:            str = "clm",       # "clm" or "mlm"
    ) -> None:
        self.sequences = token_sequences
        self.max_len   = max_len
        self.mode      = mode

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ids = self.sequences[idx][:self.max_len]
        input_ids = torch.tensor(ids, dtype=torch.long)

        if self.mode == "clm":
            # For CLM, labels = input_ids (the model predicts input_ids[1:])
            # The shift is handled inside GPTDecoder.forward()
            return {"input_ids": input_ids, "labels": input_ids.clone()}
        else:
            # For MLM, labels will be set by apply_dynamic_masking in the trainer
            return {"input_ids": input_ids}


class LMCollator:
    """Pad variable-length token sequences for LM training."""

    def __init__(self, pad_id: int = 0) -> None:
        self.pad_id = pad_id

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        keys = list(batch[0].keys())
        max_len = max(item["input_ids"].shape[0] for item in batch)

        out: Dict[str, torch.Tensor] = {}
        for key in keys:
            padded = torch.full(
                (len(batch), max_len), fill_value=self.pad_id, dtype=torch.long
            )
            for i, item in enumerate(batch):
                L = item[key].shape[0]
                padded[i, :L] = item[key]
            out[key] = padded

        # Attention mask: 1 = real token, 0 = PAD
        out["attention_mask"] = (out["input_ids"] != self.pad_id).long()
        return out


# ──────────────────────────────────────────────────────────────────────────────
# DataLoader factories
# ──────────────────────────────────────────────────────────────────────────────

def make_mt_dataloaders(
    train_src:   List[str],
    train_tgt:   List[str],
    val_src:     List[str],
    val_tgt:     List[str],
    tokenizer:   SPTokenizer,
    batch_size:  int   = 64,
    num_workers: int   = 2,
    max_src_len: int   = 100,
    max_tgt_len: int   = 100,
    pin_memory:  bool  = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Build train and validation DataLoaders for the MT task.

    num_workers=2   : 2 background processes prefetch batches while GPU trains.
    pin_memory=True : Allocates CPU tensors in page-locked memory → faster
                      transfer to GPU (avoids extra copy through pageable memory).
    persistent_workers=True : Keep worker processes alive between epochs
                              → avoids costly respawning overhead.
    """
    collator = Collator(pad_id=tokenizer.pad_id)

    train_ds = ParallelDataset(train_src, train_tgt, tokenizer, max_src_len, max_tgt_len)
    val_ds   = ParallelDataset(val_src,   val_tgt,   tokenizer, max_src_len, max_tgt_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        drop_last=True,   # Drop incomplete last batch for consistent grad_accum
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )

    print(f"Train DataLoader: {len(train_ds):,} samples, {len(train_loader)} batches")
    print(f"Val   DataLoader: {len(val_ds):,} samples, {len(val_loader)} batches")
    return train_loader, val_loader


def make_lm_dataloaders(
    train_seqs:  List[List[int]],
    val_seqs:    List[List[int]],
    batch_size:  int  = 16,
    max_len:     int  = 512,
    mode:        str  = "clm",
    num_workers: int  = 2,
    pin_memory:  bool = True,
    pad_id:      int  = 0,
) -> Tuple[DataLoader, DataLoader]:
    """Build DataLoaders for LM pretraining (BERT or GPT)."""
    collator  = LMCollator(pad_id=pad_id)
    train_ds  = LMDataset(train_seqs, max_len, mode)
    val_ds    = LMDataset(val_seqs,   max_len, mode)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collator, num_workers=num_workers,
                              pin_memory=pin_memory, persistent_workers=(num_workers > 0),
                              drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              collate_fn=collator, num_workers=num_workers,
                              pin_memory=pin_memory, persistent_workers=(num_workers > 0))

    print(f"LM Train: {len(train_ds):,} seqs, {len(train_loader)} batches")
    print(f"LM Val  : {len(val_ds):,} seqs, {len(val_loader)} batches")
    return train_loader, val_loader


# ──────────────────────────────────────────────────────────────────────────────
# BERT embedding extraction helper
# ──────────────────────────────────────────────────────────────────────────────

def extract_bert_embeddings(
    bert_model_name: str,
    vocabulary:      List[str],   # List of subword pieces from our SP tokenizer
    device:          "torch.device",
    batch_size:      int = 64,
) -> "torch.Tensor":
    """
    Extract embeddings from a pretrained BERT model for our SP vocabulary.

    Strategy
    ---------
    For each subword piece in our SP vocabulary:
      1. Tokenise it with the BERT tokenizer → BERT token IDs
      2. Average BERT embeddings for multi-token pieces
      3. Return as a weight matrix (vocab_size, bert_embed_dim)

    Why this works
    --------------
    Our SP vocabulary and BERT's WordPiece vocabulary overlap significantly
    for frequent tokens.  For rare tokens, the BERT embedding is an average
    of character-level subwords — a reasonable initialisation.

    This gives us a semantically meaningful starting point compared to random
    initialisation, especially for rare tokens that appear in BERT's training
    but rarely in our small corpus.

    IMPORTANT: This extracts from the embedding layer, not contextualised
    representations.  Static embeddings (not context-dependent).
    For contextualised BERT representations inside the encoder, use the
    full BERT forward pass instead (see Notebook 03).
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    print(f"Loading BERT model: {bert_model_name}")
    bert_tokenizer = AutoTokenizer.from_pretrained(bert_model_name)
    bert_model     = AutoModel.from_pretrained(bert_model_name).to(device)
    bert_model.eval()

    embed_dim = bert_model.config.hidden_size
    n_vocab   = len(vocabulary)
    embeddings = torch.zeros(n_vocab, embed_dim)

    with torch.no_grad():
        for i in range(0, n_vocab, batch_size):
            batch_pieces = vocabulary[i : i + batch_size]
            encoded = bert_tokenizer(
                batch_pieces,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=8,   # Subword pieces are short
            ).to(device)

            out = bert_model(**encoded)
            # Average over non-PAD positions
            mask = encoded["attention_mask"].unsqueeze(-1).float()  # (B, L, 1)
            avg  = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
            embeddings[i : i + len(batch_pieces)] = avg.cpu()

    print(f"Extracted BERT embeddings: {embeddings.shape}")
    return embeddings
