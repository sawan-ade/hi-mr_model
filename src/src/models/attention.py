"""
models/attention.py
===================
Bahdanau (additive) attention from scratch — Bahdanau et al., ICLR 2015.

Attention intuition
-------------------
In a vanilla seq2seq model, the encoder compresses the *entire* input sentence
into a single fixed-size hidden state.  This is an information bottleneck:
a 50-token sentence is squeezed into one 512-d vector.

Attention solves this by:
  1. Keeping ALL encoder hidden states (one per input token).
  2. At each decoder step, computing a *soft alignment score* between
     the current decoder state and every encoder state.
  3. Taking a weighted sum of encoder states — the "context vector" —
     where weights come from the softmax of the scores.

The decoder now has access to the FULL encoder output, attending more to
relevant source tokens at each output step.

Mathematical formulation (Bahdanau)
------------------------------------
  score(s_{t-1}, h_i) = v^T tanh(W_dec * s_{t-1} + W_enc * h_i)
  α_t = softmax(score(s_{t-1}, h_1), ..., score(s_{t-1}, h_T))
  c_t = Σ_i α_{t,i} * h_i

  where:
    s_{t-1}: decoder hidden state at step t-1
    h_i    : encoder hidden state at position i
    v, W   : learned parameters
    α      : attention weights (sums to 1, soft alignment)
    c_t    : context vector (weighted sum of encoder states)

Tensor dimensions
-----------------
  encoder_out : (batch, src_len, enc_hidden)
  decoder_hid : (batch, dec_hidden)
  energy      : (batch, src_len, 1) → (batch, src_len)
  attn_weights: (batch, src_len)    — after softmax
  context     : (batch, enc_hidden) — weighted sum
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BahdanauAttention(nn.Module):
    """
    Additive (Bahdanau) attention mechanism.

    Parameters
    ----------
    enc_hidden_dim : Dimensionality of encoder hidden states.
                     If bidirectional, this should be 2 × enc_hidden_dim.
    dec_hidden_dim : Dimensionality of decoder hidden states.
    attn_dim       : Internal projection dimension (v and W matrices).
                     Typically 256 or 512.  Smaller saves memory.
    """

    def __init__(
        self,
        enc_hidden_dim: int,
        dec_hidden_dim: int,
        attn_dim: int,
    ) -> None:
        super().__init__()

        # W_enc: projects encoder states to attention space
        # Shape: (enc_hidden_dim, attn_dim)
        self.W_enc = nn.Linear(enc_hidden_dim, attn_dim, bias=False)

        # W_dec: projects decoder hidden state to attention space
        # Shape: (dec_hidden_dim, attn_dim)
        self.W_dec = nn.Linear(dec_hidden_dim, attn_dim, bias=False)

        # v: final scalar projection; maps (batch, src_len, attn_dim) → (batch, src_len, 1)
        # No bias — the tanh already provides non-linearity
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        encoder_out: torch.Tensor,  # (batch, src_len, enc_hidden)
        decoder_hid: torch.Tensor,  # (batch, dec_hidden)
        src_mask: torch.Tensor | None = None,  # (batch, src_len) bool — True = PAD
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Bahdanau attention.

        Parameters
        ----------
        encoder_out : All encoder hidden states.
                      Shape: (batch, src_len, enc_hidden_dim)
        decoder_hid : Current decoder hidden state (last layer, forward direction).
                      Shape: (batch, dec_hidden_dim)
        src_mask    : Boolean mask where True marks padding positions.
                      Shape: (batch, src_len)
                      If provided, attention is masked to -inf at PAD positions,
                      preventing the model from "attending" to nothing.

        Returns
        -------
        context     : Weighted sum of encoder states.
                      Shape: (batch, enc_hidden_dim)
        attn_weights: Attention distribution (soft alignment).
                      Shape: (batch, src_len)
                      Use for visualisation (attention heatmaps).
        """
        batch_size, src_len, enc_hidden = encoder_out.shape

        # ── Step 1: Project encoder states ──────────────────────────────────
        # encoder_out:  (batch, src_len, enc_hidden)
        # enc_proj:     (batch, src_len, attn_dim)
        enc_proj = self.W_enc(encoder_out)

        # ── Step 2: Project decoder hidden state ────────────────────────────
        # decoder_hid:  (batch, dec_hidden)
        # dec_proj:     (batch, attn_dim)
        # Unsqueeze to broadcast across src_len:
        # dec_proj:     (batch, 1, attn_dim) → broadcasts to (batch, src_len, attn_dim)
        dec_proj = self.W_dec(decoder_hid).unsqueeze(1)

        # ── Step 3: Compute energy ───────────────────────────────────────────
        # Addition + tanh is the "additive" part of Bahdanau attention.
        # This is more expressive than the dot-product (Luong) variant
        # because it can learn non-linear interactions between enc and dec.
        # energy: (batch, src_len, attn_dim) → (batch, src_len, 1) → (batch, src_len)
        energy = self.v(torch.tanh(enc_proj + dec_proj)).squeeze(-1)

        # ── Step 4: Mask padding positions ──────────────────────────────────
        # PAD tokens carry no meaning.  Setting their energy to -inf ensures
        # softmax gives them zero weight in the attention distribution.
        if src_mask is not None:
            # src_mask: True = padding → set to -inf before softmax
            energy = energy.masked_fill(src_mask, float("-inf"))

        # ── Step 5: Softmax → attention weights ─────────────────────────────
        # attn_weights: (batch, src_len) — sums to 1 over the src_len dimension
        attn_weights = F.softmax(energy, dim=-1)

        # ── Step 6: Weighted sum (context vector) ───────────────────────────
        # attn_weights.unsqueeze(1): (batch, 1, src_len)
        # encoder_out:               (batch, src_len, enc_hidden)
        # bmm result:                (batch, 1, enc_hidden) → squeeze → (batch, enc_hidden)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_out).squeeze(1)

        return context, attn_weights


class LuongAttention(nn.Module):
    """
    Luong (multiplicative / dot-product) attention — simpler alternative.

    score(s, h) = s^T * W * h   (general variant)

    Included for ablation: Bahdanau generally outperforms Luong on
    morphologically rich languages because the additive score function
    can model asymmetric relationships between src and tgt.
    """

    def __init__(self, enc_hidden_dim: int, dec_hidden_dim: int) -> None:
        super().__init__()
        # General attention: learnable weight matrix between enc and dec spaces
        self.W = nn.Linear(enc_hidden_dim, dec_hidden_dim, bias=False)

    def forward(
        self,
        encoder_out: torch.Tensor,  # (batch, src_len, enc_hidden)
        decoder_hid: torch.Tensor,  # (batch, dec_hidden)
        src_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # W * encoder_out: (batch, src_len, dec_hidden)
        energy = torch.bmm(
            self.W(encoder_out),           # (batch, src_len, dec_hidden)
            decoder_hid.unsqueeze(-1),     # (batch, dec_hidden, 1)
        ).squeeze(-1)                      # (batch, src_len)

        if src_mask is not None:
            energy = energy.masked_fill(src_mask, float("-inf"))

        attn_weights = F.softmax(energy, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_out).squeeze(1)
        return context, attn_weights
