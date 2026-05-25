"""
models/gpt_model.py
====================
GPT-2 style decoder-only language model (~124M parameters) from scratch.

Architecture differences from original GPT-2
---------------------------------------------
Original GPT-2 (Radford et al., 2019):
  - Learned absolute position embeddings (wpe: 1024 × 768)
  - Multi-head attention (MHA)
  - LayerNorm + GELU
  - Causal language modelling only

Our implementation (as required by assignment):
  - RoPE instead of absolute PE (no wpe matrix → saves ~0.6M params)
  - GQA with num_kv_heads=2 (instead of MHA)
  - RMSNorm (instead of LayerNorm)
  - SwiGLU FFN (instead of GELU FFN)

Parameter count (≈ 124M)
-------------------------
d_model=768, num_layers=12, vocab_size=50257 (original GPT-2 tokeniser)
OR vocab_size=32000 with our shared BPE.

With vocab_size=32000:
  Embedding:    32000 × 768               = 24.6M
  Per layer ≈ 6.1M × 12                  = 73.2M
  LM head (tied):                        = 0 extra
  Total: ≈ 97.8M

With vocab_size=50257:
  Embedding:    50257 × 768               = 38.6M
  Per layer × 12:                        = 73.2M
  Total: ≈ 111.8M

For 124M exactly: use d_ff=3072 (standard BERT/GPT-2 d_ff) → ≈ 110M;
increase to d_model=768, d_ff=3072, vocab=50257 gives ≈ 124M after
accounting for additional bias terms in original GPT-2.

Causal Language Modelling (CLM)
--------------------------------
Next-token prediction: at position i, predict token i+1.
Training signal comes from ALL positions (unlike MLM which only trains on 15%).
This makes CLM significantly more data-efficient per example.

CLM loss: CrossEntropy(logits[:, :-1], input_ids[:, 1:])
  - logits[:, :-1] = predictions at positions 0..S-2
  - input_ids[:, 1:] = targets at positions 1..S-1
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer_blocks import (
    RMSNorm,
    RotaryPositionEmbedding,
    TransformerDecoderBlock,
    make_causal_mask,
)


class GPTDecoder(nn.Module):
    """
    GPT-2 style decoder-only language model with RoPE + GQA + RMSNorm.

    ~124M parameters with d_model=768, num_layers=12, d_ff=3072, vocab=50257
    (or ~98M with vocab=32000).
    """

    def __init__(
        self,
        vocab_size:   int   = 32_000,
        d_model:      int   = 768,
        num_heads:    int   = 12,
        num_kv_heads: int   = 2,
        d_ff:         int   = 3072,
        num_layers:   int   = 12,
        max_seq_len:  int   = 512,
        dropout:      float = 0.1,
        rope_base:    int   = 10_000,
        pad_id:       int   = 0,
    ) -> None:
        super().__init__()

        self.d_model    = d_model
        self.num_layers = num_layers
        self.pad_id     = pad_id

        # Token embedding — no positional embedding table (RoPE handles it)
        self.embed     = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.embed_drop = nn.Dropout(dropout)

        # Shared RoPE across all layers
        d_head  = d_model // num_heads
        self.rope = RotaryPositionEmbedding(d_head, max_seq_len, base=rope_base)

        # Causal decoder blocks
        self.layers = nn.ModuleList([
            TransformerDecoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                d_ff=d_ff,
                dropout=dropout,
                rope=self.rope,
            )
            for _ in range(num_layers)
        ])

        self.norm    = RMSNorm(d_model)
        # LM head with weight tying
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # Weight tying

        # Initialise weights following GPT-2 scaled init
        self._init_weights()

    def _init_weights(self) -> None:
        """
        GPT-2 weight initialisation (Radford et al., 2019).

        Standard deviation is scaled by 1/sqrt(2 * num_layers) for the
        residual path projection weights.  This prevents the variance
        from growing with depth.
        """
        for name, param in self.named_parameters():
            if "embed" in name and "weight" in name:
                nn.init.normal_(param, mean=0.0, std=0.02)
            elif "out_proj" in name or "w2" in name:
                # Output projections scaled by 1/√(2L)
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * self.num_layers))
            elif "weight" in name and param.dim() >= 2:
                nn.init.normal_(param, mean=0.0, std=0.02)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(
        self,
        input_ids:      torch.Tensor,              # (B, S)
        labels:         Optional[torch.Tensor] = None,  # (B, S)
        use_cache:      bool = False,
        past_kv_cache:  Optional[List[Tuple]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for CLM training or inference.

        Parameters
        ----------
        input_ids   : (B, S) token IDs
        labels      : (B, S) target token IDs.  For CLM, typically input_ids shifted
                      left by 1 position.  Positions with -100 are ignored.
        use_cache   : If True, return KV caches for incremental decoding.
        past_kv_cache: Previously computed KV caches (for inference).

        Returns
        -------
        Dict with keys: 'logits', optionally 'loss', optionally 'kv_caches'
        """
        B, S = input_ids.shape
        device = input_ids.device

        # Offset for RoPE: length of cached context
        rope_offset = 0
        if past_kv_cache is not None and past_kv_cache[0] is not None:
            rope_offset = past_kv_cache[0][0].shape[1]  # past_len

        # ── Embed tokens ─────────────────────────────────────────────────────
        x = self.embed_drop(self.embed(input_ids))  # (B, S, d_model)

        # ── Generate causal mask ─────────────────────────────────────────────
        # Total length = past_len + current S
        total_len = rope_offset + S
        causal_mask = make_causal_mask(total_len, device)
        # Slice to (1, 1, S, total_len) for cross-step masking
        causal_mask = causal_mask[:, :, rope_offset:, :]

        # ── Pass through all layers ─────────────────────────────────────────
        new_kv_caches: List[Optional[Tuple]] = []
        for i, layer in enumerate(self.layers):
            past_kv = past_kv_cache[i] if past_kv_cache is not None else None
            x, new_kv = layer(
                x,
                causal_mask=causal_mask,
                kv_cache=past_kv,
                rope_offset=rope_offset,
            )
            if use_cache:
                new_kv_caches.append(new_kv)

        x = self.norm(x)            # (B, S, d_model)
        logits = self.lm_head(x)   # (B, S, vocab_size)

        out: Dict[str, torch.Tensor] = {"logits": logits}

        if labels is not None:
            # CLM loss: shift logits and labels
            # logits[:, :-1] predicts tokens at positions 1..S
            # labels[:, 1:] are the actual tokens at positions 1..S
            shift_logits = logits[:, :-1].contiguous().view(-1, logits.size(-1))
            shift_labels = labels[:, 1:].contiguous().view(-1)
            out["loss"] = nn.CrossEntropyLoss(ignore_index=-100)(shift_logits, shift_labels)

        if use_cache:
            out["kv_caches"] = new_kv_caches

        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def generate(
        self,
        input_ids:    torch.Tensor,    # (1, prompt_len) — single sequence
        max_new_tokens: int = 100,
        temperature:  float = 1.0,
        top_k:        int   = 50,
        top_p:        float = 0.9,
        eos_id:       int   = 3,
    ) -> List[int]:
        """
        Autoregressive text generation with top-k + nucleus (top-p) sampling.

        Parameters
        ----------
        temperature : > 1 = more random, < 1 = more greedy.  1.0 = unmodified.
        top_k       : Keep only the top-k logits before sampling.
                      Eliminates very unlikely tokens from the distribution.
        top_p       : Nucleus sampling: keep smallest set of tokens whose
                      cumulative probability ≥ top_p.  More adaptive than top-k.
        """
        self.eval()
        generated = input_ids[0].tolist()
        kv_caches = None

        for _ in range(max_new_tokens):
            # Feed only the last token at each step (KV cache holds the rest)
            if kv_caches is None:
                cur_ids = input_ids
            else:
                cur_ids = torch.tensor([[generated[-1]]], device=input_ids.device)

            out = self.forward(cur_ids, use_cache=True, past_kv_cache=kv_caches)
            kv_caches = out["kv_caches"]

            # Logits at the LAST position → next token distribution
            next_token_logits = out["logits"][0, -1, :] / temperature

            # Top-k filtering
            if top_k > 0:
                topk_vals, _ = next_token_logits.topk(top_k)
                threshold = topk_vals[-1]
                next_token_logits = next_token_logits.masked_fill(
                    next_token_logits < threshold, float("-inf")
                )

            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_idx = next_token_logits.sort(descending=True)
                cum_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                # Remove tokens with cumulative probability > top_p
                sorted_logits[cum_probs > top_p] = float("-inf")
                # Restore original ordering
                next_token_logits = torch.full_like(next_token_logits, float("-inf"))
                next_token_logits.scatter_(0, sorted_idx, sorted_logits)

            probs     = F.softmax(next_token_logits, dim=-1)
            next_tok  = torch.multinomial(probs, num_samples=1).item()
            generated.append(next_tok)

            if next_tok == eos_id:
                break

        return generated[input_ids.shape[1]:]  # Return only newly generated tokens
