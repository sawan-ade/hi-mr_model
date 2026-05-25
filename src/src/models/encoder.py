"""
models/encoder.py
=================
Bidirectional LSTM encoder for the seq2seq translation model.

Why bidirectional?
------------------
A forward-only LSTM at position i only sees tokens 0..i.
For attention, the encoder state at position i should capture context from
BOTH sides (left and right).  A bidirectional LSTM runs a forward pass
(left→right) and a backward pass (right→left), concatenating the hidden
states:  h_i = [h_fwd_i ; h_bwd_i].

Hidden dimension math:
  enc_hidden_dim=512, bidirectional=True
  → encoder_out shape: (batch, src_len, 1024)  [2 × 512]
  → We project this down for the decoder init:  1024 → 512

Packed padded sequences
-----------------------
PyTorch's pack_padded_sequence + pad_packed_sequence lets the LSTM skip
computation on padding tokens.  This saves ~20-30% FLOPs on typical batches
where ~15-25% of tokens are padding.

Key shapes throughout
---------------------
  Input embedding:  (batch, src_len, embed_dim)
  Packed sequence:  (Σ valid_lengths, embed_dim)  [no padding]
  LSTM output:      (batch, src_len, 2*hidden)     [after unpacking]
  hidden h_n:       (2*num_layers, batch, hidden)
  cell  c_n:        (2*num_layers, batch, hidden)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Encoder(nn.Module):
    """
    Bidirectional LSTM encoder.

    Parameters
    ----------
    vocab_size      : Source vocabulary size (number of embedding rows)
    embed_dim       : Embedding dimensionality
    hidden_dim      : LSTM hidden state size (per direction)
    num_layers      : Number of stacked LSTM layers
    dropout         : Dropout applied between LSTM layers (not applied if num_layers=1)
    embed_dropout   : Dropout applied to embedding output (regularises rare tokens)
    pad_idx         : Padding token ID — not updated during backprop
    embedding_weight: Optional pre-initialised embedding weight (for BERT init)
    freeze_embed    : If True, embedding is not updated (useful for BERT experiments)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        embed_dropout: float = 0.1,
        pad_idx: int = 0,
        embedding_weight: torch.Tensor | None = None,
        freeze_embed: bool = False,
    ) -> None:
        super().__init__()

        # ── Embedding layer ──────────────────────────────────────────────────
        # padding_idx=pad_idx means the PAD embedding is kept as zeros and
        # receives zero gradient — important so PAD tokens don't shift embeddings.
        self.embedding = nn.Embedding(
            vocab_size, embed_dim, padding_idx=pad_idx
        )

        if embedding_weight is not None:
            # Load pre-extracted BERT embeddings
            # embedding_weight shape: (vocab_size, embed_dim)
            # Clamp vocabulary in case BERT vocab ≠ SP vocab
            n = min(embedding_weight.shape[0], vocab_size)
            self.embedding.weight.data[:n] = embedding_weight[:n]

        if freeze_embed:
            # Frozen embeddings: no gradient flows through this layer.
            # Useful as a baseline: "how much does fine-tuning BERT embeddings help?"
            self.embedding.weight.requires_grad_(False)

        self.embed_dropout = nn.Dropout(embed_dropout)

        # ── Bidirectional LSTM ───────────────────────────────────────────────
        self.rnn = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,   # Shapes: (batch, seq, features) throughout
        )

        # ── Projection: combine fwd+bwd hidden states for decoder init ───────
        # The decoder LSTM expects (num_layers, batch, hidden_dim).
        # Our bidirectional encoder produces (2*num_layers, batch, hidden_dim).
        # We concatenate the last forward and backward hidden states and
        # project from 2*hidden_dim → hidden_dim per layer.
        self.hidden_proj = nn.Linear(2 * hidden_dim, hidden_dim)
        self.cell_proj   = nn.Linear(2 * hidden_dim, hidden_dim)

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout    = nn.Dropout(dropout)

    def forward(
        self,
        src: torch.Tensor,    # (batch, src_len) — token IDs
        src_lengths: torch.Tensor,  # (batch,) — true lengths (before padding)
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Encode source sentence.

        Parameters
        ----------
        src        : Token ID tensor, shape (batch, src_len)
        src_lengths: Number of valid (non-PAD) tokens per sentence.
                     Required by pack_padded_sequence.

        Returns
        -------
        encoder_out : All encoder hidden states, shape (batch, src_len, 2*hidden_dim)
                      Passed to the attention mechanism.
        (h_n, c_n)  : Projected initial hidden/cell states for decoder,
                      each shape (num_layers, batch, hidden_dim).
        """

        # ── Step 1: Embed input tokens ───────────────────────────────────────
        # src:      (batch, src_len)
        # embedded: (batch, src_len, embed_dim)
        embedded = self.embed_dropout(self.embedding(src))

        # ── Step 2: Pack padded sequence ─────────────────────────────────────
        # pack_padded_sequence tells the LSTM to skip PAD positions.
        # enforce_sorted=False allows any ordering (useful when batches are
        # sorted by decreasing length for VRAM efficiency but we don't require it).
        packed = pack_padded_sequence(
            embedded,
            src_lengths.cpu(),  # Must be on CPU — PyTorch requirement
            batch_first=True,
            enforce_sorted=False,
        )

        # ── Step 3: Run bidirectional LSTM ───────────────────────────────────
        # outputs (packed): (Σ_lengths, 2*hidden_dim)
        # h_n:              (2*num_layers, batch, hidden_dim)
        # c_n:              (2*num_layers, batch, hidden_dim)
        packed_out, (h_n, c_n) = self.rnn(packed)

        # ── Step 4: Unpack ───────────────────────────────────────────────────
        # encoder_out: (batch, src_len, 2*hidden_dim)
        # PAD positions are re-inserted as zeros.
        encoder_out, _ = pad_packed_sequence(packed_out, batch_first=True)

        # ── Step 5: Project hidden/cell states to initialise decoder ─────────
        #
        # h_n has shape (2*num_layers, batch, hidden_dim) because bidirectional.
        # Ordering: [layer0_fwd, layer0_bwd, layer1_fwd, layer1_bwd, ...]
        #
        # We need to produce decoder init states of shape (num_layers, batch, hidden_dim).
        # Strategy: for each layer, concatenate (fwd, bwd) → 2*hidden_dim → project → hidden_dim.
        #
        # This projection is a learned combination of forward and backward context,
        # much better than just using the final forward state (which loses backward info).

        h_dec = self._project_hidden(h_n)  # (num_layers, batch, hidden_dim)
        c_dec = self._project_hidden(c_n)  # (num_layers, batch, hidden_dim)

        return encoder_out, (h_dec, c_dec)

    def _project_hidden(self, state: torch.Tensor) -> torch.Tensor:
        """
        Project bidirectional hidden states to unidirectional decoder shape.

        state: (2*num_layers, batch, hidden_dim)
        Returns: (num_layers, batch, hidden_dim)

        For each layer, we take fwd (even rows) and bwd (odd rows),
        concatenate, then apply a linear projection.
        """
        # Reshape: (2*num_layers, batch, hidden) → (num_layers, 2, batch, hidden)
        # Then permute: (num_layers, batch, 2, hidden)
        batch_size = state.size(1)
        state = state.view(self.num_layers, 2, batch_size, self.hidden_dim)
        state = state.permute(0, 2, 1, 3)          # (num_layers, batch, 2, hidden)
        state = state.reshape(self.num_layers, batch_size, 2 * self.hidden_dim)
        # Apply projection (same Linear for all layers — parameter efficient)
        # Note: we need to apply this to each layer individually
        projected = torch.stack(
            [self.hidden_proj(state[l]) for l in range(self.num_layers)],
            dim=0,
        )  # (num_layers, batch, hidden_dim)
        return torch.tanh(projected)  # tanh squashes to [-1,1] — LSTM expects this range
