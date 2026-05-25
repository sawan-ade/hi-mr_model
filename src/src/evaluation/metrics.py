"""
evaluation/metrics.py
=====================
BLEU-100 and CHRF++-100 metric computation using sacrebleu.

Why sacrebleu?
--------------
sacrebleu provides *standardised* BLEU computation:
  - Tokenisation is built-in (no need for external Moses tokenizer)
  - Results are reproducible across different systems
  - Reports BLEU on a 0-100 scale (multiplied by 100)
  - WMT/ACL now requires sacrebleu for fair comparison

BLEU (Papineni et al., 2002)
-----------------------------
Geometric mean of n-gram precision (n=1..4), with a brevity penalty
for translations shorter than the reference.

Strengths:  Fast, correlates reasonably with human judgment at corpus level.
Weaknesses: - Doesn't reward synonyms (surface-form matching only)
            - Sensitive to tokenisation (sacrebleu fixes this)
            - Unreliable on short/single-sentence outputs

CHRF++ (Popovic, 2017)
-----------------------
F-score over character n-grams + word n-grams.
  CHRF:  character n-grams only (β=1)
  CHRF+: + word unigrams
  CHRF++: + word bigrams

Why CHRF++ for Hindi-Marathi?
- Morphologically rich: conjugated forms share character sequences with base forms.
- CHRF++ captures partial morphological overlap that BLEU misses.
- Less sensitive to over-short translations (no brevity penalty like BLEU).
- Empirically outperforms BLEU as a human-correlation metric for agglutinative languages.

Scale: 0-100 (multiply by 100 for assignment reporting).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import sacrebleu
from sacrebleu.metrics import BLEU, CHRF


# ──────────────────────────────────────────────────────────────────────────────
# Metric objects (instantiate once, reuse)
# ──────────────────────────────────────────────────────────────────────────────

def build_bleu(tokenize: str = "char") -> BLEU:
    """
    Build a BLEU scorer.

    tokenize='char' : character-level tokenisation.
        Best for Devanagari because:
        - Word boundaries in Hindi/Marathi aren't always spaces
        - Handles OOV morphological variants better
    tokenize='13a'  : Moses-compatible whitespace tokenisation (standard for WMT).
    tokenize='intl' : International tokenisation (handles CJK, Devanagari).
    """
    return BLEU(tokenize=tokenize)


def build_chrf(beta: float = 2.0, word_order: int = 2) -> CHRF:
    """
    Build a CHRF++ scorer.

    beta=2        : Recall-weighted (recall is 2× more important than precision).
                    For translation, missing content is worse than extra content.
    word_order=2  : Include word bigrams (CHRF++ definition).
    """
    return CHRF(beta=beta, word_order=word_order)


# Global metric instances (reused across all evaluation calls)
_BLEU_SCORER = build_bleu("char")
_CHRF_SCORER = build_chrf(2.0, 2)


# ──────────────────────────────────────────────────────────────────────────────
# Core metric functions
# ──────────────────────────────────────────────────────────────────────────────

def compute_bleu(
    hypotheses: List[str],
    references: List[str],
    tokenize:   str = "char",
) -> float:
    """
    Compute corpus-level BLEU-100.

    Parameters
    ----------
    hypotheses : List of model-generated translations (decoded strings)
    references : List of gold reference translations (same order)
    tokenize   : sacrebleu tokenisation scheme

    Returns
    -------
    BLEU score on a 0-100 scale.

    Important: sacrebleu expects references as a list of lists (one list per
    reference translation; we typically have one reference → wrap in outer list).
    """
    if not hypotheses or not references:
        return 0.0

    scorer = BLEU(tokenize=tokenize)
    result = scorer.corpus_score(hypotheses, [references])
    return result.score  # Already 0-100


def compute_chrf(
    hypotheses: List[str],
    references: List[str],
    beta:       float = 2.0,
    word_order: int   = 2,
) -> float:
    """
    Compute corpus-level CHRF++-100.

    Returns CHRF++ score on a 0-100 scale.
    """
    if not hypotheses or not references:
        return 0.0

    scorer = CHRF(beta=beta, word_order=word_order)
    result = scorer.corpus_score(hypotheses, [references])
    return result.score  # Already 0-100


def compute_all_metrics(
    hypotheses: List[str],
    references: List[str],
) -> Dict[str, float]:
    """
    Compute BLEU-100 and CHRF++-100 in one call.
    Returns dict: {'bleu': float, 'chrf': float}
    """
    return {
        "bleu": compute_bleu(hypotheses, references),
        "chrf": compute_chrf(hypotheses, references),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Sentence-level scoring (for qualitative analysis)
# ──────────────────────────────────────────────────────────────────────────────

def sentence_bleu(hypothesis: str, reference: str) -> float:
    """
    Sentence-level BLEU.

    Note: Sentence BLEU is unreliable for short sentences
    (the brevity penalty is harsh for single sentences).
    Use corpus-level BLEU for aggregate evaluation.
    Useful mainly for ranking/sorting example translations.
    """
    result = sacrebleu.sentence_bleu(hypothesis, [reference])
    return result.score


def sentence_chrf(hypothesis: str, reference: str) -> float:
    """Sentence-level CHRF++ (more reliable than sentence BLEU)."""
    scorer = CHRF(beta=2.0, word_order=2)
    result = scorer.sentence_score(hypothesis, [reference])
    return result.score


# ──────────────────────────────────────────────────────────────────────────────
# Batch evaluation helper for training loop
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_model_on_loader(
    model,
    data_loader,
    tokenizer,
    device:         "torch.device",
    bos_id:         int,
    eos_id:         int,
    beam_width:     int = 4,
    max_decode_len: int = 128,
    max_batches:    Optional[int] = None,
) -> Dict[str, float]:
    """
    Run the model on a DataLoader, collect translations, compute metrics.

    This is passed to Seq2SeqTrainer as the `eval_fn` argument.

    Parameters
    ----------
    model        : Trained Seq2Seq model (in eval mode)
    data_loader  : Validation or test DataLoader
    tokenizer    : SPTokenizer instance for decoding
    device       : torch.device
    bos_id, eos_id : Special token IDs
    beam_width   : For beam search decoding
    max_batches  : Limit to first N batches (for fast mid-epoch eval)

    Returns
    -------
    {'bleu': float, 'chrf': float}
    """
    import torch

    model.eval()
    hypotheses: List[str] = []
    references: List[str] = []

    with torch.no_grad():
        for i, batch in enumerate(data_loader):
            if max_batches is not None and i >= max_batches:
                break

            # Handle both tuple and dict batch formats
            if isinstance(batch, (list, tuple)):
                src, src_len, tgt, tgt_len = batch[:4]
            else:
                src, src_len = batch["src"], batch["src_len"]
                tgt, tgt_len = batch["tgt"], batch["tgt_len"]

            src     = src.to(device)
            src_len = src_len.to(device)

            batch_size = src.shape[0]
            for b in range(batch_size):
                # Decode each sentence individually (beam search is not easily batched)
                src_single     = src[b:b+1]       # (1, src_len)
                src_len_single = src_len[b:b+1]   # (1,)

                token_ids, _ = model.translate(
                    src_single, src_len_single,
                    bos_id=bos_id, eos_id=eos_id,
                    beam_width=beam_width,
                    max_len=max_decode_len,
                )

                hyp = tokenizer.decode(token_ids, skip_special=True)
                ref = tokenizer.decode(
                    tgt[b].tolist(), skip_special=True
                )
                hypotheses.append(hyp)
                references.append(ref)

    return compute_all_metrics(hypotheses, references)


# ──────────────────────────────────────────────────────────────────────────────
# Failure / qualitative analysis helpers
# ──────────────────────────────────────────────────────────────────────────────

def find_worst_translations(
    hypotheses: List[str],
    references: List[str],
    sources:    List[str],
    n:          int = 10,
) -> List[Dict]:
    """
    Return the n translations with the lowest sentence-level CHRF++.

    Useful for failure analysis: understanding WHAT the model gets wrong is
    more informative than knowing the average BLEU score.

    Common failure modes:
    1. Rare words: model outputs UNK or a plausible but wrong synonym
    2. Long sentences: attention fails to align across > 30 tokens
    3. Hallucinations: model generates fluent but semantically wrong text
    4. Length errors: model outputs much shorter/longer than reference
    """
    scored = []
    for hyp, ref, src in zip(hypotheses, references, sources):
        score = sentence_chrf(hyp, ref)
        scored.append({
            "source": src,
            "hypothesis": hyp,
            "reference": ref,
            "chrf": score,
            "hyp_len": len(hyp.split()),
            "ref_len": len(ref.split()),
            "length_diff": len(hyp.split()) - len(ref.split()),
        })

    scored.sort(key=lambda x: x["chrf"])
    return scored[:n]


def find_best_translations(
    hypotheses: List[str],
    references: List[str],
    sources:    List[str],
    n:          int = 10,
) -> List[Dict]:
    """Return n translations with the highest sentence-level CHRF++."""
    scored = []
    for hyp, ref, src in zip(hypotheses, references, sources):
        scored.append({
            "source": src,
            "hypothesis": hyp,
            "reference": ref,
            "chrf": sentence_chrf(hyp, ref),
        })
    scored.sort(key=lambda x: x["chrf"], reverse=True)
    return scored[:n]
