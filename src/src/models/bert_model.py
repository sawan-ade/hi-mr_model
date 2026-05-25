"""
models/bert_model.py
====================
BERT-like bidirectional encoder (~110M parameters) from scratch.

Architecture differences from original BERT
-------------------------------------------
Original BERT (Devlin et al., 2019):
  - Sinusoidal + learned absolute position embeddings
  - Multi-head attention (MHA)
  - LayerNorm + GELU
  - NSP + MLM objectives

Our implementation (as required by assignment):
  - RoPE (no learned positional embedding matrix)
  - Grouped Query Attention (GQA)
  - RMSNorm
  - MLM only (NSP removed — shown to hurt downstream tasks by Liu et al., 2019)
  - SwiGLU FFN

Parameter count
---------------
d_model=768, num_layers=12, vocab_size=32000:
  Embedding:     32000 × 768               =  24.6M
  Per layer:
    QK (GQA, Hkv=2): 768×(12×64) + 768×(2×64) = 688k
    V:                768×(2×64)               =  98k
    Out proj:         768×768                  = 590k
    FFN (SwiGLU):     3 × 768×2048             = 4.7M
    RMSNorm (×2):     2 × 768                  = 1.5k
  Per layer total: ≈ 6.1M × 12 layers        =  73.2M
  LM head (tied): shared with embedding, 0 extra params
  Total ≈ 24.6M + 73.2M ≈ ~97M → close to 110M
  (Scale up: d_ff=3072 → ≈ 110M)

Masked Language Modelling (MLM)
--------------------------------
1. Randomly select 15% of tokens for masking.
2. Of selected: 80% replaced with [MASK], 10% random token, 10% unchanged.
3. Predict original token only at masked positions.
4. Loss: CrossEntropy at masked positions only (not the full sequence).

The 10% random / 10% unchanged prevents the model from "lazily" learning
to always predict the identity at non-mask positions.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .transformer_blocks import (
    RMSNorm,
    RotaryPositionEmbedding,
    TransformerEncoderBlock,
)


class BERTEncoder(nn.Module):
    """
    BERT-like bidirectional encoder with RoPE + GQA + RMSNorm.

    ~110M parameters with d_model=768, num_layers=12, d_ff=3072.
    """

    def __init__(
        self,
        vocab_size: int = 32_000,
        d_model:    int = 768,
        num_heads:  int = 12,
        num_kv_heads: int = 2,
        d_ff:       int = 3072,
        num_layers: int = 12,
        max_seq_len: int = 512,
        dropout:    float = 0.1,
        rope_base:  int = 10_000,
        pad_id:     int = 0,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.pad_id  = pad_id

        # ── Token embedding ──────────────────────────────────────────────────
        # No positional embedding table — positions are handled by RoPE inside GQA.
        # This saves max_seq_len × d_model parameters.
        self.embed     = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.embed_drop = nn.Dropout(dropout)

        # ── Shared RoPE (same instance passed to every layer) ─────────────────
        # Sharing the RoPE instance (and its cos/sin cache) across layers
        # saves memory: no duplicate tables.
        d_head = d_model // num_heads
        self.rope = RotaryPositionEmbedding(d_head, max_seq_len, base=rope_base)

        # ── Transformer encoder blocks ────────────────────────────────────────
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                d_ff=d_ff,
                dropout=dropout,
                rope=self.rope,
            )
            for _ in range(num_layers)
        ])

        # ── Final norm (pre-LM-head) ──────────────────────────────────────────
        self.norm = RMSNorm(d_model)

    def make_padding_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Attention mask: (B, 1, 1, S) — True = ignore (PAD token).
        Broadcast-compatible with attention score tensor (B, H, S, S).
        """
        # input_ids: (B, S)
        pad_mask = (input_ids == self.pad_id)       # (B, S)
        return pad_mask.unsqueeze(1).unsqueeze(2)   # (B, 1, 1, S)

    def forward(
        self,
        input_ids: torch.Tensor,                    # (B, S)
        attention_mask: Optional[torch.Tensor] = None,  # (B, 1, 1, S)
    ) -> torch.Tensor:
        """
        Returns contextualised representations for all positions.

        Output shape: (B, S, d_model)
        """
        if attention_mask is None:
            attention_mask = self.make_padding_mask(input_ids)

        # Embed tokens (no positional embedding — handled by RoPE)
        x = self.embed_drop(self.embed(input_ids))  # (B, S, d_model)

        # Pass through all transformer layers
        for layer in self.layers:
            x = layer(x, mask=attention_mask)

        return self.norm(x)  # (B, S, d_model)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class BERTForMLM(nn.Module):
    """
    BERT encoder wrapped with a Masked Language Modelling head.

    The LM head projects d_model → vocab_size.
    We tie the LM head weights to the embedding matrix (weight tying):
      - Halves the LM head parameter count
      - Prevents the model from memorising token→ID mappings separately
      - Standard in BERT, GPT-2, and most modern LMs
    """

    def __init__(self, encoder: BERTEncoder) -> None:
        super().__init__()
        self.encoder = encoder

        # Intermediate transform (matches original BERT "prediction transform")
        self.transform = nn.Sequential(
            nn.Linear(encoder.d_model, encoder.d_model),
            nn.GELU(),
            RMSNorm(encoder.d_model),
        )

        # Tied LM head: output projection reuses the embedding weight
        # embed.weight: (vocab_size, d_model)
        # We decode with the TRANSPOSE: (d_model, vocab_size) → logits
        self.lm_head = nn.Linear(
            encoder.d_model,
            encoder.embed.weight.shape[0],  # vocab_size
            bias=True,
        )
        # Weight tying
        self.lm_head.weight = encoder.embed.weight

    def forward(
        self,
        input_ids:     torch.Tensor,          # (B, S)
        attention_mask: Optional[torch.Tensor] = None,
        labels:         Optional[torch.Tensor] = None,  # (B, S) — -100 = ignore
    ) -> Dict[str, torch.Tensor]:
        """
        Returns a dict with 'loss' and 'logits'.

        labels: Same shape as input_ids.
                Positions with label == -100 are NOT included in the loss.
                This is standard: only masked positions contribute to the MLM loss.
        """
        hidden = self.encoder(input_ids, attention_mask)  # (B, S, d_model)
        hidden = self.transform(hidden)                   # (B, S, d_model)
        logits = self.lm_head(hidden)                     # (B, S, vocab_size)

        out: Dict[str, torch.Tensor] = {"logits": logits}

        if labels is not None:
            # Flatten for cross-entropy: (B*S, vocab_size) vs (B*S,)
            # ignore_index=-100 means PAD and non-masked positions don't contribute
            loss = nn.CrossEntropyLoss(ignore_index=-100)(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
            )
            out["loss"] = loss

        return out


# ──────────────────────────────────────────────────────────────────────────────
# Dynamic MLM masking pipeline
# ──────────────────────────────────────────────────────────────────────────────

def apply_dynamic_masking(
    input_ids:   torch.Tensor,  # (B, S)
    vocab_size:  int,
    mask_token_id: int,
    pad_id:      int = 0,
    bos_id:      int = 2,
    eos_id:      int = 3,
    mlm_prob:    float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply BERT-style dynamic masking to a batch of token IDs.

    "Dynamic" masking = masking is applied at training time (not pre-processed),
    so each epoch sees a different random mask for the same sentence.
    This is the RoBERTa (Liu et al., 2019) improvement over static masking.

    Masking strategy (BERT paper, Section 3.1)
    ------------------------------------------
    For each selected position:
      80% probability → replace with [MASK] token
      10% probability → replace with a random vocabulary token
      10% probability → keep original (unchanged)

    Why keep 10% unchanged?
    -----------------------
    The model never sees [MASK] tokens at inference time (fine-tuning or
    translation).  Keeping some tokens unchanged teaches the model to produce
    good representations for all tokens, not just masked ones.

    Parameters
    ----------
    input_ids     : (B, S) token IDs
    vocab_size    : Size of vocabulary (for random token replacement)
    mask_token_id : ID of the [MASK] special token
    pad_id, bos_id, eos_id : Special token IDs that MUST NOT be masked

    Returns
    -------
    masked_input_ids : (B, S) — input to the model
    labels           : (B, S) — -100 except at masked positions (original token ID)
    """
    device = input_ids.device
    B, S   = input_ids.shape

    # Labels start as -100 (all ignored)
    labels = torch.full_like(input_ids, fill_value=-100)

    # ── Step 1: Create masking probability matrix ─────────────────────────────
    prob_matrix = torch.full((B, S), fill_value=mlm_prob, device=device)

    # Do NOT mask special tokens (PAD, BOS, EOS)
    special_mask = (
        (input_ids == pad_id)
        | (input_ids == bos_id)
        | (input_ids == eos_id)
    )
    prob_matrix.masked_fill_(special_mask, 0.0)

    # Bernoulli sample: True = this position is selected for masking
    selected = torch.bernoulli(prob_matrix).bool()  # (B, S)

    # ── Step 2: Assign labels at selected positions ───────────────────────────
    labels[selected] = input_ids[selected]  # Store original token ID as label

    # ── Step 3: Apply the 80/10/10 rule ──────────────────────────────────────
    masked_input_ids = input_ids.clone()

    # 80%: replace with [MASK]
    mask_positions = selected & (torch.rand(B, S, device=device) < 0.8)
    masked_input_ids[mask_positions] = mask_token_id

    # 10%: replace with random token (from remaining 20% of selected)
    random_positions = selected & ~mask_positions & (torch.rand(B, S, device=device) < 0.5)
    random_tokens = torch.randint(0, vocab_size, (B, S), device=device)
    masked_input_ids[random_positions] = random_tokens[random_positions]

    # 10%: keep original — nothing to do (already cloned)

    return masked_input_ids, labels
