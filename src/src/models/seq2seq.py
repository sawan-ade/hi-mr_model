"""
models/seq2seq.py
=================
Full Seq2Seq model combining Encoder + Decoder.
Handles forward pass, inference, and shared embeddings.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .encoder import Encoder
from .decoder import Decoder, beam_search_decode


class Seq2Seq(nn.Module):
    """
    End-to-end Seq2Seq model with Bahdanau attention.

    Architecture
    ------------
    Encoder: Bidirectional LSTM  (src → context vectors)
    Attention: Bahdanau additive  (alignment scores at each decode step)
    Decoder: Unidirectional LSTM  (context + prev token → next token)

    Optional: Shared Embedding Matrix
    ----------------------------------
    Hindi and Marathi share the Devanagari script and ~40-50% vocabulary.
    A shared embedding matrix has vocab_size rows instead of 2 × vocab_size,
    reducing parameters and improving generalisation on rare tokens that appear
    in one language but not the other.

    Precondition for sharing: Both languages use the SAME SentencePiece model
    (trained on their concatenated corpora) — then the same ID maps to the same
    subword piece in both directions, making the shared matrix semantically valid.
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embed_dim: int,
        enc_hidden_dim: int,
        dec_hidden_dim: int,
        enc_num_layers: int = 2,
        dec_num_layers: int = 2,
        enc_dropout: float = 0.3,
        dec_dropout: float = 0.3,
        embed_dropout: float = 0.1,
        attn_dim: int = 256,
        pad_idx: int = 0,
        shared_embeddings: bool = True,
        enc_embedding_weight: Optional[torch.Tensor] = None,
        tgt_embedding_weight: Optional[torch.Tensor] = None,
        freeze_encoder_embed: bool = False,
        freeze_decoder_embed: bool = False,
    ) -> None:
        super().__init__()

        # Bidirectional encoder → output dim is 2 × enc_hidden_dim
        enc_out_dim = 2 * enc_hidden_dim

        self.encoder = Encoder(
            vocab_size=src_vocab_size,
            embed_dim=embed_dim,
            hidden_dim=enc_hidden_dim,
            num_layers=enc_num_layers,
            dropout=enc_dropout,
            embed_dropout=embed_dropout,
            pad_idx=pad_idx,
            embedding_weight=enc_embedding_weight,
            freeze_embed=freeze_encoder_embed,
        )

        self.decoder = Decoder(
            vocab_size=tgt_vocab_size,
            embed_dim=embed_dim,
            enc_hidden_dim=enc_out_dim,
            dec_hidden_dim=dec_hidden_dim,
            num_layers=dec_num_layers,
            dropout=dec_dropout,
            embed_dropout=embed_dropout,
            attn_dim=attn_dim,
            pad_idx=pad_idx,
            embedding_weight=tgt_embedding_weight,
            freeze_embed=freeze_decoder_embed,
        )

        # Tie encoder and decoder embeddings (shared vocabulary required)
        if shared_embeddings and src_vocab_size == tgt_vocab_size:
            # Point decoder embedding to the same tensor as encoder embedding.
            # This means gradients from both paths update a single embedding matrix.
            # Memory saved: vocab_size × embed_dim floats (e.g. 16k×256×4B ≈ 16MB)
            self.decoder.embedding.weight = self.encoder.embedding.weight

        self.pad_idx = pad_idx

    def make_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        """
        Create a boolean mask where True = padding position.
        Shape: (batch, src_len)
        Used to prevent attention from attending to PAD tokens.
        """
        return src == self.pad_idx  # (batch, src_len)

    def forward(
        self,
        src: torch.Tensor,          # (batch, src_len)
        src_lengths: torch.Tensor,  # (batch,)
        tgt: torch.Tensor,          # (batch, tgt_len)
        teacher_forcing_ratio: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Training forward pass.

        Returns
        -------
        logits    : (batch, tgt_len-1, vocab_size) — raw (unnormalised) scores
        attn_maps : (batch, tgt_len-1, src_len)   — attention alignment matrices
        """
        src_mask = self.make_src_mask(src)  # (batch, src_len)

        # Encode: all_states + decoder init hidden
        encoder_out, (h, c) = self.encoder(src, src_lengths)
        # encoder_out: (batch, src_len, 2*enc_hidden)
        # h, c:        (dec_num_layers, batch, dec_hidden)

        # Decode: teacher-forced over the full target sequence
        logits, attn_maps = self.decoder(
            tgt=tgt,
            encoder_out=encoder_out,
            init_hidden=(h, c),
            src_mask=src_mask,
            teacher_forcing_ratio=teacher_forcing_ratio,
        )

        return logits, attn_maps

    @torch.no_grad()
    def translate(
        self,
        src: torch.Tensor,          # (1, src_len) — single sentence
        src_lengths: torch.Tensor,  # (1,)
        bos_id: int,
        eos_id: int,
        beam_width: int = 4,
        max_len: int = 128,
        length_penalty: float = 0.6,
    ) -> Tuple[list, torch.Tensor]:
        """
        Inference: encode src, beam-search decode.

        Returns
        -------
        token_ids  : List of generated token IDs (without BOS/EOS)
        attn_maps  : (tgt_len, src_len) — attention weights for heatmap
        """
        self.eval()
        device = src.device

        src_mask = self.make_src_mask(src)
        encoder_out, (h, c) = self.encoder(src, src_lengths)

        token_ids = beam_search_decode(
            decoder=self.decoder,
            encoder_out=encoder_out,
            init_hidden=(h, c),
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=self.pad_idx,
            beam_width=beam_width,
            max_len=max_len,
            length_penalty=length_penalty,
            src_mask=src_mask,
            device=str(device),
        )

        # Return placeholder attn for API consistency
        attn_placeholder = torch.zeros(len(token_ids), src.size(1))
        return token_ids, attn_placeholder

    def count_parameters(self) -> int:
        """Count trainable parameters (useful for logging)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_weights(self) -> None:
        """
        Xavier uniform initialisation for all linear layers.

        Why Xavier?
        -----------
        Initialises weights such that the variance of activations stays
        consistent across layers.  For tanh activations (used in attention),
        Xavier is better than He initialisation (which assumes ReLU).
        LSTM weights are initialised to orthogonal (built into PyTorch's LSTM),
        so we skip those here and target projection layers.
        """
        for name, param in self.named_parameters():
            if "embedding" in name:
                nn.init.uniform_(param, -0.1, 0.1)
            elif "weight" in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
