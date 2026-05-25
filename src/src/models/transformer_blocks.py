"""
models/transformer_blocks.py
=============================
Modern Transformer primitives from scratch — as required by Assignment Part II.

Implements:
  1. RMSNorm     — Root Mean Square Layer Normalisation (Zhang & Sennrich, 2019)
  2. RoPE        — Rotary Position Embedding (Su et al., 2021)
  3. GQA         — Grouped Query Attention (Ainslie et al., 2023)
  4. SwiGLU      — Swish-Gated Linear Unit FFN (Shazeer, 2020)
  5. TransformerBlock — Combines all of the above

All shapes are annotated inline.  Read the docstrings top-to-bottom to build
a mental model before trying to understand the code.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════════════
# 1. RMSNorm
# ═══════════════════════════════════════════════════════════════════════════════

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalisation.
    Reference: Zhang & Sennrich, NeurIPS 2019.

    LayerNorm computes:
        y = (x - μ) / sqrt(σ² + ε) * γ + β

    RMSNorm removes the mean-centring (μ subtraction) and bias (β):
        y = x / RMS(x) * γ
        where RMS(x) = sqrt(mean(x²) + ε)

    Why RMSNorm?
    ------------
    1. Speed: No mean computation → ~15% faster than LayerNorm at large d_model.
    2. Stability: The scale-invariant property of RMS normalisation still
       prevents internal covariate shift; removing the mean is sufficient.
    3. Modern adoption: LLaMA, Gemma, GPT-NeoX all use RMSNorm over LayerNorm.
    4. Fewer parameters: No bias parameter β (saves d_model params per layer).

    Shape: (*, d_model) → (*, d_model)
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps   = eps
        # Learnable scale parameter γ, initialised to 1 (identity transform initially)
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., d_model)
        # Compute RMS along the last dimension
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        # Normalise and scale
        # Cast back to input dtype (handles fp16 training correctly)
        return (x.float() / rms * self.weight.float()).to(x.dtype)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. RoPE (Rotary Position Embedding)
# ═══════════════════════════════════════════════════════════════════════════════

class RotaryPositionEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).
    Reference: RoFormer, Su et al., 2021.

    Mathematical intuition
    ----------------------
    Standard sinusoidal PE *adds* positional information to the embedding:
        x_i' = x_i + PE(i)

    RoPE *rotates* the query/key vector in complex space by an angle proportional
    to its position:
        rotate(q_i, θ_i) = q_i × e^{iθ_i}

    This means the dot product <q_i, k_j> naturally encodes RELATIVE position
    (i - j), because:
        <rotate(q,i), rotate(k,j)> = <q, k> × e^{i(θ_i - θ_j)}

    Why RoPE is better than sinusoidal PE
    --------------------------------------
    1. Extrapolation: Relative positions are encoded → the model generalises
       to sequence lengths longer than seen during training.
    2. No extra parameters: Unlike learned absolute PE, RoPE has no weights.
    3. Attention-layer integration: Applied inside the Q/K projection, not
       to the input embedding → positional info is attention-specific.
    4. Modern adoption: LLaMA, Mistral, Falcon, Gemma all use RoPE.

    Implementation
    --------------
    We precompute cos/sin tables up to max_seq_len and slice them at forward time.

    For a vector x of dimension d, RoPE applies 2D rotations to pairs (x_{2i}, x_{2i+1}):
        [x_{2i}', x_{2i+1}'] = [x_{2i}*cos - x_{2i+1}*sin,
                                 x_{2i}*sin + x_{2i+1}*cos]
    where angle = position × θ_i = position × base^{-2i/d}.

    Tensor shapes
    -------------
    cos, sin : (max_seq_len, d_head // 2)  stored in buffer (no grad)
    x        : (..., seq_len, d_head)
    output   : (..., seq_len, d_head)
    """

    def __init__(
        self,
        d_head: int,        # Per-head dimension (d_model // num_heads)
        max_seq_len: int = 4096,
        base: int = 10_000, # θ base frequency; 10k standard; increase for longer ctx
    ) -> None:
        super().__init__()
        self.d_head = d_head

        # Compute inverse frequencies: θ_i = 1 / base^{2i/d}
        # Shape: (d_head // 2,)
        inv_freq = 1.0 / (base ** (torch.arange(0, d_head, 2).float() / d_head))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Precompute cos/sin tables for positions 0..max_seq_len-1
        self._build_cache(max_seq_len)

    def _build_cache(self, max_seq_len: int) -> None:
        """Precompute cos and sin tables. Called once at init and if seq_len exceeds cache."""
        # positions: (max_seq_len,)
        t = torch.arange(max_seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        # Outer product: freqs[i, j] = i * inv_freq[j]
        # freqs: (max_seq_len, d_head // 2)
        freqs = torch.outer(t, self.inv_freq)
        # Concatenate to cover all d_head dimensions: cos/sin shape (max_seq_len, d_head)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cache", emb.cos(), persistent=False)
        self.register_buffer("sin_cache", emb.sin(), persistent=False)
        self._cached_len = max_seq_len

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """
        Rotate half the dimensions — implements the complex rotation.

        For a vector [x1, x2, x3, x4, ...], returns [-x2, x1, -x4, x3, ...].
        Combined with cos/sin: x*cos + rotate_half(x)*sin gives the rotation.
        """
        x1 = x[..., : x.shape[-1] // 2]   # First half
        x2 = x[..., x.shape[-1] // 2 :]   # Second half
        return torch.cat([-x2, x1], dim=-1)

    def forward(
        self,
        x: torch.Tensor,    # (..., seq_len, d_head)
        offset: int = 0,    # For KV-cache: start position in the sequence
    ) -> torch.Tensor:
        """Apply RoPE rotations to x."""
        seq_len = x.shape[-2]

        # Extend cache if needed (handles sequences longer than initial max_seq_len)
        if offset + seq_len > self._cached_len:
            self._build_cache(offset + seq_len + 1024)

        cos = self.cos_cache[offset : offset + seq_len]  # (seq_len, d_head)
        sin = self.sin_cache[offset : offset + seq_len]  # (seq_len, d_head)

        # Broadcast to batch/head dimensions: unsqueeze(0) for batch, can broadcast
        return x * cos + self._rotate_half(x) * sin


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Grouped Query Attention (GQA)
# ═══════════════════════════════════════════════════════════════════════════════

class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention (GQA).
    Reference: Ainslie et al., EMNLP 2023.

    Standard MHA: each of Q, K, V has num_heads heads.
    GQA: Q has num_heads heads; K, V have num_kv_heads heads (num_kv_heads ≤ num_heads).
         Each group of (num_heads // num_kv_heads) Q heads shares one K, V head.

    Why GQA reduces memory
    ----------------------
    During inference, we cache K and V for all previously processed tokens (KV cache).
    KV cache size = 2 × num_kv_heads × d_head × seq_len × bytes_per_element.
    With GQA (num_kv_heads=2, num_heads=12):
        KV cache is 2/12 × the MHA KV cache — 6× reduction.
    This is critical for long sequences and large batch sizes.

    Mathematical equivalence to MHA
    ---------------------------------
    When num_kv_heads == num_heads, GQA reduces to standard MHA.
    When num_kv_heads == 1, GQA reduces to Multi-Query Attention (Shazeer, 2019).
    GQA (num_kv_heads ∈ {2..num_heads-1}) is a principled middle ground.

    Key shapes
    ----------
    B = batch, S = seq_len, H = num_heads, Hkv = num_kv_heads, d = d_head
    q_proj output: (B, S, H, d)
    k_proj output: (B, S, Hkv, d)
    v_proj output: (B, S, Hkv, d)
    After repeat:  k, v → (B, S, H, d)  [each KV head repeated H//Hkv times]
    Attention out: (B, H, S, d) → (B, S, H*d) after reshape
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        dropout: float = 0.0,
        rope: Optional[RotaryPositionEmbedding] = None,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"

        self.num_heads    = num_heads
        self.num_kv_heads = num_kv_heads
        self.d_head       = d_model // num_heads
        self.groups       = num_heads // num_kv_heads  # Q heads per KV head
        self.scale        = self.d_head ** -0.5

        # Separate projections for Q, K, V
        # Q projects to (num_heads × d_head)
        # K, V project to (num_kv_heads × d_head)  ← the GQA saving
        self.q_proj = nn.Linear(d_model, num_heads    * self.d_head, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.d_head, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.rope    = rope

    def forward(
        self,
        x: torch.Tensor,                         # (B, S, d_model)
        mask: Optional[torch.Tensor] = None,     # (B, 1, S, S) bool — True = mask out
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        rope_offset: int = 0,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Parameters
        ----------
        x        : Input tensor (B, S, d_model)
        mask     : Causal or padding mask; True positions are masked to -inf
        kv_cache : Cached (k, v) from previous steps for incremental decoding.
                   k shape: (B, past_len, Hkv, d_head); v: same.
        rope_offset: Position offset for cached tokens.

        Returns
        -------
        out      : (B, S, d_model)
        new_kv   : Updated KV cache (or None if kv_cache not provided)
        """
        B, S, _ = x.shape

        # ── Project Q, K, V ─────────────────────────────────────────────────
        # q: (B, S, H, d_head)
        # k: (B, S, Hkv, d_head)
        # v: (B, S, Hkv, d_head)
        q = self.q_proj(x).view(B, S, self.num_heads, self.d_head)
        k = self.k_proj(x).view(B, S, self.num_kv_heads, self.d_head)
        v = self.v_proj(x).view(B, S, self.num_kv_heads, self.d_head)

        # ── Apply RoPE to Q and K ─────────────────────────────────────────────
        if self.rope is not None:
            # Transpose to (..., seq, d_head) for RoPE: (B, H, S, d)
            q = q.transpose(1, 2)  # (B, H, S, d)
            k = k.transpose(1, 2)  # (B, Hkv, S, d)
            q = self.rope(q, offset=rope_offset)
            k = self.rope(k, offset=rope_offset)
            q = q.transpose(1, 2)  # back to (B, S, H, d)
            k = k.transpose(1, 2)  # back to (B, S, Hkv, d)

        # ── KV Cache (for inference) ──────────────────────────────────────────
        new_kv = None
        if kv_cache is not None:
            cached_k, cached_v = kv_cache
            k = torch.cat([cached_k, k], dim=1)  # (B, past+S, Hkv, d)
            v = torch.cat([cached_v, v], dim=1)
            new_kv = (k, v)

        kv_len = k.shape[1]

        # ── Expand KV heads to match Q heads ─────────────────────────────────
        # Each K, V head is shared among `groups` Q heads.
        # repeat_interleave repeats each slice `groups` times along the head dim:
        # (B, kv_len, Hkv, d) → (B, kv_len, H, d)
        k = k.repeat_interleave(self.groups, dim=2)  # (B, kv_len, H, d)
        v = v.repeat_interleave(self.groups, dim=2)  # (B, kv_len, H, d)

        # ── Compute scaled dot-product attention ──────────────────────────────
        # Rearrange to (B, H, S, d) and (B, H, kv_len, d)
        q = q.transpose(1, 2)  # (B, H, S, d)
        k = k.transpose(1, 2)  # (B, H, kv_len, d)
        v = v.transpose(1, 2)  # (B, H, kv_len, d)

        # Scaled dot-product: (B, H, S, d) × (B, H, d, kv_len) → (B, H, S, kv_len)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if mask is not None:
            # mask: (B, 1, S, kv_len) — True = mask out
            attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum: (B, H, S, kv_len) × (B, H, kv_len, d) → (B, H, S, d)
        out = torch.matmul(attn_weights, v)  # (B, H, S, d)

        # ── Merge heads and project ───────────────────────────────────────────
        # (B, H, S, d) → (B, S, H, d) → (B, S, H*d=d_model)
        out = out.transpose(1, 2).contiguous().view(B, S, -1)
        out = self.out_proj(out)  # (B, S, d_model)

        return out, new_kv


# ═══════════════════════════════════════════════════════════════════════════════
# 4. SwiGLU FFN
# ═══════════════════════════════════════════════════════════════════════════════

class SwiGLUFFN(nn.Module):
    """
    SwiGLU Feed-Forward Network.
    Reference: Shazeer 2020 (GLU Variants Improve Transformer).

    Standard FFN:
        FFN(x) = max(0, xW_1 + b_1) W_2 + b_2   [ReLU]

    SwiGLU:
        FFN(x) = (Swish(xW_1) ⊙ xW_3) W_2
        Swish(x) = x * sigmoid(x) = x * σ(x)

    The ⊙ is element-wise multiplication (gating).

    Why SwiGLU?
    -----------
    1. Smooth activation: Swish is smooth everywhere, unlike ReLU which has
       a non-differentiable kink at 0.  Smoother gradients → more stable training.
    2. Gating mechanism: The V gate (xW_3) learns to modulate which features
       to pass through, acting like an attention mechanism within the FFN.
    3. Empirical results: LLaMA, PaLM, Gemma all use SwiGLU and report improved
       performance over GELU/ReLU at the same compute budget.

    Parameter note
    --------------
    Standard FFN with d_model=768, d_ff=3072 has 2 × 768×3072 parameters.
    SwiGLU needs 3 matrices (W_1, W_2, W_3) but d_ff is typically reduced
    to 2/3 × 4×d_model ≈ 2048 to keep the parameter count similar.
    The multiple_of argument rounds up to ensure hardware-friendly dimensions.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        multiple_of: int = 256,  # Round d_ff to this multiple for efficiency
    ) -> None:
        super().__init__()
        # Round d_ff to multiple_of for efficient CUDA kernel alignment
        d_ff = multiple_of * ((d_ff + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(d_model, d_ff, bias=False)  # Gate (Swish)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)  # Projection back
        self.w3 = nn.Linear(d_model, d_ff, bias=False)  # Value

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, d_model)
        # Gate: Swish(xW_1)  →  (B, S, d_ff)
        # Value: xW_3        →  (B, S, d_ff)
        # Element-wise gate × value then project back
        gate = F.silu(self.w1(x))      # SiLU = Swish = x * sigmoid(x)
        val  = self.w3(x)
        hidden = self.dropout(gate * val)   # (B, S, d_ff)
        return self.w2(hidden)              # (B, S, d_model)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Transformer Block (Encoder-style: bidirectional)
# ═══════════════════════════════════════════════════════════════════════════════

class TransformerEncoderBlock(nn.Module):
    """
    Pre-norm Transformer encoder block (BERT-style, bidirectional).

    Pre-norm architecture: norm is applied BEFORE the sublayer, not after.
    Reference: "On Layer Normalization in the Transformer Architecture" (Xiong 2020).
    Pre-norm is more stable than post-norm for deep models (>12 layers).

    Structure:
        x = x + Attention(RMSNorm(x))   [self-attention with residual]
        x = x + FFN(RMSNorm(x))         [feed-forward with residual]
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        rope: Optional[RotaryPositionEmbedding] = None,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn  = GroupedQueryAttention(
            d_model=d_model,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            dropout=dropout,
            rope=rope,
        )
        self.norm2 = RMSNorm(d_model)
        self.ffn   = SwiGLUFFN(d_model, d_ff, dropout=dropout)
        self.drop  = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Pre-norm attention with residual
        attn_out, _ = self.attn(self.norm1(x), mask=mask)
        x = x + self.drop(attn_out)
        # Pre-norm FFN with residual
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Transformer Block (Decoder-style: causal)
# ═══════════════════════════════════════════════════════════════════════════════

class TransformerDecoderBlock(nn.Module):
    """
    Causal (decoder-only) Transformer block for GPT-style autoregressive LM.

    Key difference from encoder block: uses a causal mask so position i
    can only attend to positions 0..i (not future tokens).

    The causal mask is typically generated once outside the block and passed in.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        rope: Optional[RotaryPositionEmbedding] = None,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn  = GroupedQueryAttention(
            d_model=d_model,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            dropout=dropout,
            rope=rope,
        )
        self.norm2 = RMSNorm(d_model)
        self.ffn   = SwiGLUFFN(d_model, d_ff, dropout=dropout)
        self.drop  = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: Optional[torch.Tensor] = None,  # (1, 1, S, S) upper-triangular
        kv_cache: Optional[Tuple] = None,
        rope_offset: int = 0,
    ) -> Tuple[torch.Tensor, Optional[Tuple]]:
        normed = self.norm1(x)
        attn_out, new_kv = self.attn(
            normed,
            mask=causal_mask,
            kv_cache=kv_cache,
            rope_offset=rope_offset,
        )
        x = x + self.drop(attn_out)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x, new_kv


# ═══════════════════════════════════════════════════════════════════════════════
# Utilities: causal mask generation, shape verification
# ═══════════════════════════════════════════════════════════════════════════════

def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    Generate a causal (autoregressive) attention mask.

    Returns a (1, 1, seq_len, seq_len) boolean tensor.
    True positions will be masked to -inf in attention scores.

    The upper triangle (i < j) is True → position i cannot see future position j.
    """
    # triu with diagonal=1: everything strictly above the diagonal is True
    mask = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device),
        diagonal=1,
    )
    return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, S, S)


def verify_shapes() -> None:
    """Unit test for all custom components. Run this cell after importing."""
    print("Running shape verification tests…")
    B, S, d = 2, 32, 768
    H, Hkv  = 12, 2
    d_ff    = 3072
    device  = torch.device("cpu")

    x = torch.randn(B, S, d)

    # RMSNorm
    norm = RMSNorm(d)
    out  = norm(x)
    assert out.shape == (B, S, d), f"RMSNorm shape {out.shape}"
    print("  ✓ RMSNorm")

    # RoPE
    rope = RotaryPositionEmbedding(d // H, max_seq_len=512)
    q    = torch.randn(B, H, S, d // H)
    q_rot = rope(q)
    assert q_rot.shape == q.shape, f"RoPE shape {q_rot.shape}"
    print("  ✓ RoPE")

    # GQA
    gqa  = GroupedQueryAttention(d, H, Hkv, rope=rope)
    mask = make_causal_mask(S, device)
    out, _ = gqa(x, mask=mask)
    assert out.shape == (B, S, d), f"GQA shape {out.shape}"
    print("  ✓ GQA")

    # SwiGLU
    ffn = SwiGLUFFN(d, d_ff)
    out = ffn(x)
    assert out.shape == (B, S, d), f"SwiGLU shape {out.shape}"
    print("  ✓ SwiGLU")

    # Full encoder block
    rope = RotaryPositionEmbedding(d // H, max_seq_len=512)
    blk  = TransformerEncoderBlock(d, H, Hkv, d_ff, rope=rope)
    out  = blk(x)
    assert out.shape == (B, S, d), f"EncoderBlock shape {out.shape}"
    print("  ✓ TransformerEncoderBlock")

    # Full decoder block with causal mask
    dec_blk = TransformerDecoderBlock(d, H, Hkv, d_ff, rope=rope)
    out, _  = dec_blk(x, causal_mask=mask)
    assert out.shape == (B, S, d), f"DecoderBlock shape {out.shape}"
    print("  ✓ TransformerDecoderBlock")

    print("\nAll shape verification tests passed!")


if __name__ == "__main__":
    verify_shapes()
