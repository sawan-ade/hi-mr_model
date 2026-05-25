"""
utils/plotting.py
=================
Publication-quality plot generation for all training metrics and analysis.
All plots are saved automatically to the plots/ directory.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — works on headless Colab/Kaggle
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi":        150,
    "figure.facecolor":  "white",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "legend.fontsize":   10,
})

COLORS = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0"]


# ──────────────────────────────────────────────────────────────────────────────

def plot_training_curves(
    train_losses: List[float],
    val_losses:   List[float],
    train_bleus:  Optional[List[float]] = None,
    val_bleus:    Optional[List[float]] = None,
    train_chrfs:  Optional[List[float]] = None,
    val_chrfs:    Optional[List[float]] = None,
    save_dir:     str = "/content/adivaani/plots",
    experiment:   str = "seq2seq",
) -> None:
    """
    Generate the three required plots:
      1. Train / Val Loss
      2. Train / Val BLEU-100
      3. Train / Val CHRF++-100

    All saved as high-resolution PNG files.
    """
    os.makedirs(save_dir, exist_ok=True)
    epochs = list(range(1, len(train_losses) + 1))

    # ── 1. Loss plot ─────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, color=COLORS[0], linewidth=2, label="Train Loss")
    ax.plot(epochs, val_losses,   color=COLORS[1], linewidth=2, linestyle="--",
            label="Val Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title(f"{experiment} — Training & Validation Loss")
    ax.legend()
    _add_best_marker(ax, val_losses, epochs, "min")
    fig.tight_layout()
    path = os.path.join(save_dir, f"{experiment}_loss.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")

    # ── 2. BLEU-100 plot ─────────────────────────────────────────────────────
    if train_bleus and val_bleus:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs[:len(train_bleus)], train_bleus, color=COLORS[0], linewidth=2,
                label="Train BLEU-100")
        ax.plot(epochs[:len(val_bleus)],   val_bleus,   color=COLORS[1], linewidth=2,
                linestyle="--", label="Val BLEU-100")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("BLEU (0–100)")
        ax.set_title(f"{experiment} — BLEU-100")
        ax.legend()
        _add_best_marker(ax, val_bleus, epochs[:len(val_bleus)], "max")
        fig.tight_layout()
        path = os.path.join(save_dir, f"{experiment}_bleu.png")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {path}")

    # ── 3. CHRF++-100 plot ────────────────────────────────────────────────────
    if train_chrfs and val_chrfs:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs[:len(train_chrfs)], train_chrfs, color=COLORS[0], linewidth=2,
                label="Train CHRF++-100")
        ax.plot(epochs[:len(val_chrfs)],   val_chrfs,   color=COLORS[1], linewidth=2,
                linestyle="--", label="Val CHRF++-100")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("CHRF++ (0–100)")
        ax.set_title(f"{experiment} — CHRF++-100")
        ax.legend()
        _add_best_marker(ax, val_chrfs, epochs[:len(val_chrfs)], "max")
        fig.tight_layout()
        path = os.path.join(save_dir, f"{experiment}_chrf.png")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {path}")


def _add_best_marker(ax, values: List[float], epochs: List[int], mode: str) -> None:
    """Add a star marker at the best epoch."""
    if not values:
        return
    fn = min if mode == "min" else max
    best_val = fn(values)
    best_ep  = epochs[values.index(best_val)]
    ax.axvline(x=best_ep, color="gray", linewidth=1, linestyle=":", alpha=0.6)
    ax.annotate(
        f"Best: {best_val:.2f}",
        xy=(best_ep, best_val),
        xytext=(best_ep + 0.5, best_val),
        fontsize=9,
        color="gray",
    )


def plot_attention_heatmap(
    attn_weights:   np.ndarray,   # (tgt_len, src_len)
    src_tokens:     List[str],
    tgt_tokens:     List[str],
    title:          str = "Attention Heatmap",
    save_path:      Optional[str] = None,
) -> None:
    """
    Visualise attention alignment as a heatmap.

    A good attention matrix should show diagonal alignment for similar-language
    pairs (Hindi→Marathi, which are syntactically very similar).
    Off-diagonal patterns indicate reordering or errors.
    """
    fig, ax = plt.subplots(figsize=(
        max(6, len(src_tokens) * 0.6),
        max(4, len(tgt_tokens) * 0.5)
    ))

    im = ax.imshow(attn_weights, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax.set_xticks(range(len(src_tokens)))
    ax.set_yticks(range(len(tgt_tokens)))
    ax.set_xticklabels(src_tokens, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(tgt_tokens, fontsize=8)
    ax.set_xlabel("Source tokens")
    ax.set_ylabel("Target tokens")
    ax.set_title(title)

    # Annotate cells with weights > 0.1
    for i in range(len(tgt_tokens)):
        for j in range(len(src_tokens)):
            w = attn_weights[i, j]
            if w > 0.1:
                ax.text(j, i, f"{w:.2f}", ha="center", va="center",
                        fontsize=6, color="white" if w > 0.5 else "black")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def plot_comparison_bar(
    experiments: Dict[str, Dict[str, float]],
    metrics:     List[str] = ("bleu", "chrf"),
    save_path:   Optional[str] = None,
    title:       str = "Model Comparison",
) -> None:
    """
    Bar chart comparing multiple experiments across metrics.

    experiments = {
        'Random Embed':     {'bleu': 12.3, 'chrf': 28.5},
        'Frozen BERT':      {'bleu': 14.1, 'chrf': 30.2},
        'Trainable BERT':   {'bleu': 15.8, 'chrf': 32.1},
    }
    """
    names  = list(experiments.keys())
    n_exp  = len(names)
    n_met  = len(metrics)
    x      = np.arange(n_exp)
    width  = 0.8 / n_met

    fig, ax = plt.subplots(figsize=(max(8, n_exp * 1.5), 5))

    for i, metric in enumerate(metrics):
        vals = [experiments[name].get(metric, 0) for name in names]
        bars = ax.bar(
            x + (i - n_met / 2 + 0.5) * width,
            vals,
            width=width * 0.9,
            color=COLORS[i % len(COLORS)],
            label=metric.upper(),
            alpha=0.85,
        )
        # Value labels on bars
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.3,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Score (0–100)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def plot_vocab_stats(
    vocab_freq:   Dict[str, int],
    save_dir:     str = "/content/adivaani/plots",
    experiment:   str = "tokenizer",
) -> None:
    """Plot vocabulary frequency distribution (Zipf's law visualisation)."""
    os.makedirs(save_dir, exist_ok=True)

    freqs = sorted(vocab_freq.values(), reverse=True)
    ranks = list(range(1, len(freqs) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Linear scale
    axes[0].plot(ranks[:500], freqs[:500], color=COLORS[0])
    axes[0].set_xlabel("Rank")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Top-500 Token Frequencies")

    # Log-log (Zipf's law — should be linear)
    axes[1].loglog(ranks, freqs, color=COLORS[1], linewidth=1)
    axes[1].set_xlabel("Rank (log)")
    axes[1].set_ylabel("Frequency (log)")
    axes[1].set_title("Zipf's Law Plot (log-log)")

    fig.suptitle(f"{experiment} — Vocabulary Statistics", y=1.02)
    fig.tight_layout()
    path = os.path.join(save_dir, f"{experiment}_vocab_stats.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_token_length_distribution(
    src_lengths: List[int],
    tgt_lengths: List[int],
    save_dir:    str = "/content/adivaani/plots",
    experiment:  str = "data",
) -> None:
    """Histogram of token counts for src and tgt."""
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, lengths, label, color in [
        (axes[0], src_lengths, "Hindi (src)", COLORS[0]),
        (axes[1], tgt_lengths, "Marathi (tgt)", COLORS[1]),
    ]:
        arr = np.array(lengths)
        ax.hist(arr, bins=50, color=color, alpha=0.7, edgecolor="white")
        ax.axvline(arr.mean(), color="red", linestyle="--", linewidth=1.5,
                   label=f"Mean: {arr.mean():.1f}")
        ax.axvline(np.median(arr), color="orange", linestyle=":", linewidth=1.5,
                   label=f"Median: {np.median(arr):.1f}")
        ax.set_xlabel("Token count")
        ax.set_ylabel("Sentence count")
        ax.set_title(f"{label} length distribution")
        ax.legend(fontsize=9)

    fig.tight_layout()
    path = os.path.join(save_dir, f"{experiment}_length_dist.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_perplexity_curve(
    train_losses: List[float],
    val_losses:   List[float],
    save_dir:     str = "/content/adivaani/plots",
    experiment:   str = "lm",
) -> None:
    """Plot perplexity (2^loss) rather than raw loss for LM pretraining."""
    os.makedirs(save_dir, exist_ok=True)
    epochs = list(range(1, len(train_losses) + 1))

    train_ppl = [2 ** l for l in train_losses]
    val_ppl   = [2 ** l for l in val_losses]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(epochs, train_losses, color=COLORS[0], linewidth=2, label="Train")
    axes[0].plot(epochs, val_losses,   color=COLORS[1], linewidth=2, linestyle="--", label="Val")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_title(f"{experiment} — Loss")
    axes[0].legend()

    # Perplexity
    axes[1].plot(epochs, train_ppl, color=COLORS[0], linewidth=2, label="Train PPL")
    axes[1].plot(epochs, val_ppl,   color=COLORS[1], linewidth=2, linestyle="--", label="Val PPL")
    axes[1].set_ylabel("Perplexity")
    axes[1].set_xlabel("Epoch")
    axes[1].set_title(f"{experiment} — Perplexity")
    axes[1].legend()

    fig.tight_layout()
    path = os.path.join(save_dir, f"{experiment}_ppl.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
