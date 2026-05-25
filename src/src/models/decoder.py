"""
models/decoder.py
=================
LSTM decoder with Bahdanau attention, teacher forcing, and beam search.

Decoder step (one token at a time)
-----------------------------------
At each decoding step t:

  1. Embed the previous token y_{t-1}
  2. Concatenate with the context vector c_{t-1} from the previous step
     (or zeros at step 0)
  3. Feed into LSTM:   input = [embed(y_{t-1}); c_{t-1}]
                       (h_t, c_t) = LSTM([embed; context], (h_{t-1}, c_{t-1}))
  4. Compute attention using the new hidden state h_t and all encoder states
     → new context vector c_t and attention weights α_t
  5. Predict next token:   logits_t = W [h_t ; c_t ; embed(y_{t-1})]

Why concatenate context at the LSTM INPUT (not just the output)?
-----------------------------------------------------------------
Providing context at the input lets the LSTM's gating mechanism (forget/input gates)
decide *how much* context to integrate at each step, rather than simply adding it
to the output.  This was the original Luong et al. design; empirically stronger.

Teacher forcing
---------------
During training: feed the GROUND TRUTH y_{t-1} as the decoder input at step t.
During inference: feed the MODEL'S OWN prediction (greedy or beam search).

The mismatch between these two regimes is *exposure bias* (the model never
sees its own mistakes during training → unstable at inference time).
We address this with scheduled sampling: linearly anneal teacher_forcing_ratio
from 1.0 to 0.3 over training, exposing the model to its own outputs gradually.

Beam search
-----------
Greedy decoding: at each step, take argmax over vocabulary.  Simple but suboptimal.
Beam search: maintain K partial hypotheses at each step; expand all; keep top K.
  - Breadth-first exploration of the output space
  - Length penalty (Wu et al.): score / (length^alpha) prevents short-sentence bias
  - Typical beam_width = 4-5; diminishing returns beyond 8

Tensor shapes (key)
-------------------
  decoder input (one step):  (batch, 1, embed_dim + enc_hidden*2)
  LSTM output  (one step):   (batch, 1, dec_hidden)
  context vector:            (batch, enc_hidden*2)
  logits (one step):         (batch, tgt_vocab_size)
  attention weights:         (batch, src_len)
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import BahdanauAttention


class Decoder(nn.Module):
    """
    Single-step LSTM decoder.

    The decoder is called one step at a time (not over the full sequence),
    which gives flexibility for both teacher forcing and inference decoding.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        enc_hidden_dim: int,   # 2*hidden if encoder is bidirectional
        dec_hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        embed_dropout: float = 0.1,
        attn_dim: int = 256,
        pad_idx: int = 0,
        embedding_weight: torch.Tensor | None = None,
        freeze_embed: bool = False,
    ) -> None:
        super().__init__()

        self.vocab_size    = vocab_size
        self.dec_hidden_dim = dec_hidden_dim
        self.enc_hidden_dim = enc_hidden_dim

        # ── Embedding ────────────────────────────────────────────────────────
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        if embedding_weight is not None:
            n = min(embedding_weight.shape[0], vocab_size)
            self.embedding.weight.data[:n] = embedding_weight[:n]
        if freeze_embed:
            self.embedding.weight.requires_grad_(False)
        self.embed_dropout = nn.Dropout(embed_dropout)

        # ── Attention ────────────────────────────────────────────────────────
        self.attention = BahdanauAttention(enc_hidden_dim, dec_hidden_dim, attn_dim)

        # ── LSTM ─────────────────────────────────────────────────────────────
        # Input = embed(y_{t-1}) + context vector from previous step
        # We feed context at INPUT so LSTM gates can modulate it.
        self.rnn = nn.LSTM(
            input_size=embed_dim + enc_hidden_dim,  # embedding + context
            hidden_size=dec_hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        # ── Output projection ─────────────────────────────────────────────────
        # Concatenate [h_t, c_t, embed(y_{t-1})] for the final prediction.
        # This "deep output" (Pascanu et al., 2014) gives the model more
        # paths to combine evidence before predicting the next token.
        self.out_proj = nn.Linear(
            dec_hidden_dim + enc_hidden_dim + embed_dim,
            vocab_size,
        )

        self.dropout = nn.Dropout(dropout)
        self.num_layers = num_layers

    def forward_step(
        self,
        input_token: torch.Tensor,    # (batch,) — current token IDs
        hidden: Tuple[torch.Tensor, torch.Tensor],  # (h, c): each (num_layers, batch, dec_hidden)
        encoder_out: torch.Tensor,    # (batch, src_len, enc_hidden)
        src_mask: Optional[torch.Tensor] = None,    # (batch, src_len)
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """
        Single decoder step.

        Returns
        -------
        logits      : Unnormalised next-token scores, shape (batch, vocab_size)
        (h_n, c_n)  : Updated LSTM states, each (num_layers, batch, dec_hidden)
        attn_weights: Attention alignment, shape (batch, src_len)
        """
        # ── 1. Embed current token ─────────────────────────────────────────
        # input_token: (batch,) → unsqueeze → (batch, 1)
        # embedded:    (batch, 1, embed_dim)
        embedded = self.embed_dropout(self.embedding(input_token.unsqueeze(1)))

        # ── 2. Compute attention context ─────────────────────────────────────
        # We use the LAST layer's hidden state as the query for attention.
        # hidden[0]: (num_layers, batch, dec_hidden)
        # hidden[0][-1]: (batch, dec_hidden) — last layer
        dec_query = hidden[0][-1]  # (batch, dec_hidden)
        context, attn_weights = self.attention(encoder_out, dec_query, src_mask)
        # context:      (batch, enc_hidden)
        # attn_weights: (batch, src_len)

        # ── 3. Concatenate embedding + context → LSTM input ──────────────────
        # context.unsqueeze(1): (batch, 1, enc_hidden)
        # rnn_input:            (batch, 1, embed_dim + enc_hidden)
        rnn_input = torch.cat([embedded, context.unsqueeze(1)], dim=-1)

        # ── 4. LSTM step ──────────────────────────────────────────────────────
        # rnn_out:   (batch, 1, dec_hidden)
        # (h_n,c_n): (num_layers, batch, dec_hidden)
        rnn_out, (h_n, c_n) = self.rnn(rnn_input, hidden)
        rnn_out = rnn_out.squeeze(1)  # (batch, dec_hidden)

        # ── 5. Deep output projection ─────────────────────────────────────────
        # Concatenate hidden state, context, and embedding for rich prediction.
        # embedded.squeeze(1): (batch, embed_dim)
        combined = torch.cat(
            [rnn_out, context, embedded.squeeze(1)], dim=-1
        )  # (batch, dec_hidden + enc_hidden + embed_dim)
        combined = self.dropout(combined)
        logits = self.out_proj(combined)  # (batch, vocab_size)

        return logits, (h_n, c_n), attn_weights

    def forward(
        self,
        tgt: torch.Tensor,            # (batch, tgt_len) — target token IDs
        encoder_out: torch.Tensor,    # (batch, src_len, enc_hidden)
        init_hidden: Tuple[torch.Tensor, torch.Tensor],
        src_mask: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full decoding over a target sequence (training mode).

        Teacher forcing
        ---------------
        At each step t with probability `teacher_forcing_ratio`:
          USE TEACHER: feed tgt[:, t] (ground truth)
          USE MODEL:   feed argmax(logits_{t-1}) (model's own prediction)

        This is scheduled sampling: setting teacher_forcing_ratio=1.0 early
        in training gives fast convergence; annealing to 0.3 near the end
        reduces exposure bias.

        Parameters
        ----------
        tgt                  : Target token IDs (batch, tgt_len).
                               tgt[:, 0] should be BOS; tgt[:, -1] should be EOS.
        encoder_out          : All encoder hidden states (batch, src_len, enc_hidden).
        init_hidden          : Decoder initial (h, c), each (num_layers, batch, dec_hid).
        src_mask             : Padding mask for attention.
        teacher_forcing_ratio: Probability of using ground truth at each step.

        Returns
        -------
        all_logits  : (batch, tgt_len-1, vocab_size) — predictions for each output step
        all_attn    : (batch, tgt_len-1, src_len)    — attention weights for analysis
        """
        batch_size, tgt_len = tgt.shape
        src_len = encoder_out.size(1)
        vocab_size = self.vocab_size

        # Buffers to accumulate per-step outputs
        all_logits = torch.zeros(batch_size, tgt_len - 1, vocab_size,
                                 device=encoder_out.device)
        all_attn   = torch.zeros(batch_size, tgt_len - 1, src_len,
                                 device=encoder_out.device)

        hidden = init_hidden
        # The first input is always BOS (tgt[:, 0])
        current_token = tgt[:, 0]  # (batch,)

        for t in range(1, tgt_len):
            logits, hidden, attn_w = self.forward_step(
                current_token, hidden, encoder_out, src_mask
            )
            all_logits[:, t - 1] = logits
            all_attn[:, t - 1]   = attn_w

            # Decide next input: teacher forcing vs. model output
            if random.random() < teacher_forcing_ratio:
                current_token = tgt[:, t]          # Ground truth
            else:
                current_token = logits.argmax(-1)  # Model prediction

        return all_logits, all_attn


# ──────────────────────────────────────────────────────────────────────────────
# Beam search
# ──────────────────────────────────────────────────────────────────────────────

def beam_search_decode(
    decoder: Decoder,
    encoder_out: torch.Tensor,         # (1, src_len, enc_hidden) — single sentence
    init_hidden: Tuple[torch.Tensor, torch.Tensor],
    bos_id: int,
    eos_id: int,
    pad_id: int,
    beam_width: int = 4,
    max_len: int = 128,
    length_penalty: float = 0.6,       # Wu et al. α; 0 = no penalty, 1 = divide by len
    src_mask: Optional[torch.Tensor] = None,
    device: str = "cpu",
) -> List[int]:
    """
    Beam search decoding for a single sentence.

    Algorithm
    ---------
    1. Initialise beam with one hypothesis: ([BOS], score=0, hidden=init_hidden)
    2. At each step:
       a. For each live hypothesis, run one decoder step → logits (vocab_size)
       b. Compute log-probs; add to hypothesis score
       c. Generate all (beam_width × vocab_size) candidates
       d. Keep top beam_width (by score/len_penalty)
       e. Move completed (EOS) hypotheses to 'finished'
    3. Return best finished hypothesis (or force-end if max_len reached)

    Length penalty (Wu et al., 2016)
    ---------------------------------
    Without a penalty, beam search prefers short hypotheses because
    log-probs accumulate negatively: a 5-token sentence has a higher
    total log-prob than a 10-token sentence even if the latter is better.

    Normalised score = sum(log_probs) / ((5 + len) / 6) ^ alpha

    With alpha=0.6, the penalty is mild: it slightly discourages very short
    translations without forcing long ones.

    Time complexity: O(beam_width × vocab_size × max_len)
    """
    decoder.eval()

    # Each element of `beams`:
    # (score, token_ids, (h, c))
    # score: cumulative log-probability (negative, larger = better)
    # token_ids: list of generated token IDs so far (including BOS)
    beams: List[Tuple[float, List[int], Tuple[torch.Tensor, torch.Tensor]]] = [
        (0.0, [bos_id], init_hidden)
    ]
    finished: List[Tuple[float, List[int]]] = []

    with torch.no_grad():
        for step in range(max_len):
            if not beams:
                break

            all_candidates: List[Tuple[float, List[int], Tuple[torch.Tensor, torch.Tensor]]] = []

            for score, token_ids, hidden in beams:
                last_token = torch.tensor(
                    [token_ids[-1]], dtype=torch.long, device=device
                )  # (1,)

                logits, new_hidden, _ = decoder.forward_step(
                    last_token, hidden, encoder_out, src_mask
                )
                # logits: (1, vocab_size)
                log_probs = F.log_softmax(logits[0], dim=-1)  # (vocab_size,)

                # Top-K expansion: only keep the best beam_width candidates
                # per hypothesis to avoid O(vocab) storage
                topk_log_probs, topk_ids = log_probs.topk(beam_width)

                for log_p, tok_id in zip(topk_log_probs, topk_ids):
                    new_score = score + log_p.item()
                    new_ids   = token_ids + [tok_id.item()]

                    if tok_id.item() == eos_id:
                        # Hypothesis complete — apply length penalty and store
                        length = len(new_ids) - 1  # exclude BOS
                        lp = ((5 + length) / 6) ** length_penalty
                        finished.append((new_score / lp, new_ids))
                    else:
                        all_candidates.append((new_score, new_ids, new_hidden))

            # Keep top beam_width live hypotheses (higher score = better)
            all_candidates.sort(key=lambda x: x[0], reverse=True)
            beams = all_candidates[:beam_width]

            if len(finished) >= beam_width:
                break

    if not finished:
        # No hypothesis reached EOS: return the best live hypothesis
        if beams:
            finished = [(b[0], b[1]) for b in beams]
        else:
            return [bos_id, eos_id]

    # Return the highest-scoring complete hypothesis
    finished.sort(key=lambda x: x[0], reverse=True)
    best_ids = finished[0][1]

    # Remove BOS and EOS for the returned sequence
    return [t for t in best_ids if t not in (bos_id, eos_id, pad_id)]
