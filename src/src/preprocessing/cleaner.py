"""
preprocessing/cleaner.py
========================
Unicode-aware cleaning pipeline for Hindi–Marathi parallel corpora.

Why cleaning matters
--------------------
1. Noisy sentence pairs (HTML tags, transliterated English, alignment errors)
   introduce *false negatives* during training – the model learns inconsistent
   translations for the same source pattern, degrading BLEU.
2. Devanagari has Unicode quirks: multiple ways to represent the same character
   (composed vs. decomposed nukta, zero-width joiners, etc.).  If not
   normalised, the same word can appear as 2-3 different token sequences →
   inflated vocabulary, higher OOV rate.
3. Very long sentences dominate GPU memory and force tiny batches.  Filtering
   them keeps VRAM usage predictable.

Memory note
-----------
All cleaning is done line-by-line (generator-based), so even a 10M-line corpus
can be cleaned with O(1) extra memory.  No full dataset is ever loaded into RAM.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Generator, Iterable, Iterator, List, Optional, Tuple

# ──────────────────────────────────────────────────────────────────────────────
# Unicode ranges (Devanagari)
# ──────────────────────────────────────────────────────────────────────────────

# U+0900–U+097F: Devanagari block (covers all Hindi + Marathi characters)
# U+0200–U+024F: Latin Extended-B (we *allow* a small Latin fraction for proper nouns)
_DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
_LATIN_PATTERN      = re.compile(r"[A-Za-z]")
_DIGITS_PATTERN     = re.compile(r"[\u0966-\u096F0-9]")  # Devanagari + ASCII digits

# Patterns for noisy text we want to REMOVE entirely
_URL_PATTERN        = re.compile(r"https?://\S+|www\.\S+")
_HTML_PATTERN       = re.compile(r"<[^>]+>")
_EMAIL_PATTERN      = re.compile(r"\S+@\S+\.\S+")
_REPEATED_PUNCT     = re.compile(r"([।,!?;:।])\1{2,}")  # 3+ repeated punctuation

# Devanagari-specific: collapse multiple spaces (common after nukta removal)
_MULTI_SPACE        = re.compile(r"  +")

# Punctuation normalisation map
# Maps common Unicode variants to their ASCII/standard equivalents
_PUNCT_MAP = str.maketrans({
    "\u2018": "'",   # LEFT SINGLE QUOTATION MARK
    "\u2019": "'",   # RIGHT SINGLE QUOTATION MARK
    "\u201C": '"',   # LEFT DOUBLE QUOTATION MARK
    "\u201D": '"',   # RIGHT DOUBLE QUOTATION MARK
    "\u2013": "-",   # EN DASH
    "\u2014": "-",   # EM DASH
    "\u2026": "...", # HORIZONTAL ELLIPSIS
    "\u00A0": " ",   # NO-BREAK SPACE → regular space
    "\u200B": "",    # ZERO WIDTH SPACE → remove
    "\u200C": "",    # ZERO WIDTH NON-JOINER → remove (common in Devanagari OCR noise)
    "\u200D": "",    # ZERO WIDTH JOINER → remove
    "\uFEFF": "",    # BOM → remove
})


# ──────────────────────────────────────────────────────────────────────────────
# Low-level character/string operations
# ──────────────────────────────────────────────────────────────────────────────

def unicode_normalize(text: str) -> str:
    """
    Apply NFC normalisation then remove control characters.

    NFC (Canonical Decomposition, followed by Canonical Composition):
    - Ensures characters like anusvara (ं) composed with a preceding consonant
      are stored as a single code point rather than a base + combining mark.
    - This is crucial: without NFC, the same word has multiple byte-level
      representations, causing the tokeniser to treat them as different types.

    Control characters (category "C" in Unicode) include null bytes, DEL, etc.
    found in web-scraped corpora; they cause issues in SentencePiece training.
    """
    text = unicodedata.normalize("NFC", text)
    # Remove Unicode control characters (Cc) except tab and newline
    text = "".join(
        ch for ch in text
        if unicodedata.category(ch) not in ("Cc", "Cf") or ch in ("\t", "\n")
    )
    return text


def normalize_punctuation(text: str) -> str:
    """
    Map curly quotes, dashes, etc. to their ASCII equivalents.

    Why: Different web scrapers produce different quote styles.
    If not normalised, the tokeniser learns 3 different 'say' tokens
    depending on the quotation mark used → wasted vocabulary budget.
    """
    return text.translate(_PUNCT_MAP)


def remove_noise(text: str) -> str:
    """Remove URLs, HTML tags, email addresses, and repeated punctuation."""
    text = _URL_PATTERN.sub("", text)
    text = _HTML_PATTERN.sub("", text)
    text = _EMAIL_PATTERN.sub("", text)
    text = _REPEATED_PUNCT.sub(r"\1", text)  # Keep first occurrence
    return text


def clean_whitespace(text: str) -> str:
    """Collapse multiple spaces; strip leading/trailing whitespace."""
    text = _MULTI_SPACE.sub(" ", text)
    return text.strip()


# ──────────────────────────────────────────────────────────────────────────────
# Sentence-level filters
# ──────────────────────────────────────────────────────────────────────────────

def is_valid_length(tokens: List[str], min_len: int = 3, max_len: int = 100) -> bool:
    """
    Length filter on whitespace tokens.

    min_len=3  : Single/two-word sentences are rarely meaningful translations
    max_len=100: Prevents extreme-length sentences that monopolise GPU memory.
                 On a T4 (16GB) with batch_size=64 and embed_dim=256,
                 a 200-token sentence requires ~4× the memory of a 50-token one.
    """
    n = len(tokens)
    return min_len <= n <= max_len


def length_ratio_ok(src_tokens: List[str], tgt_tokens: List[str],
                    max_ratio: float = 2.5) -> bool:
    """
    Reject pairs where one side is much shorter/longer than the other.

    Hindi and Marathi are syntactically similar (both SOV, Devanagari script).
    A ratio > 2.5 strongly suggests a mis-aligned pair.

    Memory note: Only the token lists (already computed) are used here — O(1).
    """
    if not src_tokens or not tgt_tokens:
        return False
    ratio = max(len(src_tokens), len(tgt_tokens)) / (
        min(len(src_tokens), len(tgt_tokens)) + 1e-9
    )
    return ratio <= max_ratio


def has_sufficient_devanagari(text: str, threshold: float = 0.5) -> bool:
    """
    Reject lines where fewer than `threshold` fraction of characters are Devanagari.

    Rationale: Some parallel corpora contain partially transliterated sentences
    (e.g., "यह COVID-19 pandemic है।" is fine, but "This is random English text"
    should not appear in a Hindi corpus and will hurt BLEU on actual Hindi output).

    threshold=0.5 is intentionally lenient to allow:
      - Proper nouns in Latin script ("Microsoft", "WHO")
      - Numbers
    while rejecting fully-Latin or garbage lines.
    """
    if not text:
        return False
    devanagari_count = sum(1 for ch in text if _DEVANAGARI_PATTERN.match(ch))
    return devanagari_count / max(len(text), 1) >= threshold


def is_duplicate_pair(src: str, tgt: str,
                      seen: Optional[set] = None) -> bool:
    """
    Check if this (src, tgt) pair has been seen before.

    Returns True if it IS a duplicate (i.e., should be dropped).
    `seen` is a mutable set passed in from the caller — avoids rebuilding
    per-call.  Memory cost: O(unique pairs × avg bytes per pair).
    """
    if seen is None:
        return False
    key = (src, tgt)
    if key in seen:
        return True
    seen.add(key)
    return False


# ──────────────────────────────────────────────────────────────────────────────
# Full pipeline
# ──────────────────────────────────────────────────────────────────────────────

def clean_sentence(text: str) -> str:
    """
    Apply the full single-sentence cleaning pipeline.

    Order matters:
      1. Unicode normalise first — ensures regex patterns match correctly
      2. Remove noise (URLs etc.) — before punctuation map, which may alter patterns
      3. Normalise punctuation
      4. Clean whitespace last — mop up any gaps left by earlier steps
    """
    text = unicode_normalize(text)
    text = remove_noise(text)
    text = normalize_punctuation(text)
    text = clean_whitespace(text)
    return text


def clean_parallel_corpus(
    src_lines: Iterable[str],
    tgt_lines: Iterable[str],
    min_len: int = 3,
    max_len: int = 100,
    max_ratio: float = 2.5,
    devanagari_threshold: float = 0.5,
    deduplicate: bool = True,
) -> Generator[Tuple[str, str], None, None]:
    """
    Generator that yields cleaned (src, tgt) pairs.

    Using a generator (yield) rather than building a list means:
    - Entire corpus never needs to fit in RAM
    - Can be chained with tokeniser training without materialising

    Parameters
    ----------
    src_lines, tgt_lines : Iterables of raw text lines (e.g., open file handles)
    min_len, max_len     : Token-count window for sentence length filter
    max_ratio            : Max allowed length ratio between src and tgt
    devanagari_threshold : Min fraction of Devanagari characters in each line
    deduplicate          : If True, maintain a seen-set and drop exact duplicates

    Yields
    ------
    (cleaned_src, cleaned_tgt) pairs that pass ALL filters
    """
    seen: Optional[set] = set() if deduplicate else None

    total = kept = 0
    drop_short = drop_long = drop_ratio = drop_script = drop_dup = 0

    for raw_src, raw_tgt in zip(src_lines, tgt_lines):
        total += 1

        # Step 1 – clean individual sentences
        src = clean_sentence(raw_src)
        tgt = clean_sentence(raw_tgt)

        # Step 2 – skip empty lines
        if not src or not tgt:
            drop_short += 1
            continue

        # Step 3 – length filter
        src_tok = src.split()
        tgt_tok = tgt.split()

        if not is_valid_length(src_tok, min_len, min_len):
            drop_short += 1
            continue
        if not is_valid_length(src_tok, min_len, max_len) or \
           not is_valid_length(tgt_tok, min_len, max_len):
            drop_long += 1
            continue

        # Step 4 – length ratio filter
        if not length_ratio_ok(src_tok, tgt_tok, max_ratio):
            drop_ratio += 1
            continue

        # Step 5 – Devanagari script check
        if not has_sufficient_devanagari(src, devanagari_threshold) or \
           not has_sufficient_devanagari(tgt, devanagari_threshold):
            drop_script += 1
            continue

        # Step 6 – deduplication
        if is_duplicate_pair(src, tgt, seen):
            drop_dup += 1
            continue

        kept += 1
        yield src, tgt

    # Print final stats to stdout (captured in notebook output)
    print(f"\n{'='*50}")
    print(f"Cleaning summary")
    print(f"{'='*50}")
    print(f"  Total pairs read  : {total:>10,}")
    print(f"  Too short         : {drop_short:>10,}")
    print(f"  Too long          : {drop_long:>10,}")
    print(f"  Bad length ratio  : {drop_ratio:>10,}")
    print(f"  Wrong script      : {drop_script:>10,}")
    print(f"  Duplicates        : {drop_dup:>10,}")
    print(f"  Pairs kept        : {kept:>10,}  ({100*kept/max(total,1):.1f}%)")
    print(f"{'='*50}\n")


def load_and_clean(
    src_path: str,
    tgt_path: str,
    **kwargs,
) -> Tuple[List[str], List[str]]:
    """
    Convenience wrapper: reads two parallel files and returns cleaned lists.

    Memory note: Materialises the full cleaned corpus into two Python lists.
    For corpora > ~2M lines, consider keeping the generator and writing
    directly to a cleaned file instead.
    """
    src_lines_out: List[str] = []
    tgt_lines_out: List[str] = []

    with open(src_path, "r", encoding="utf-8") as fs, \
         open(tgt_path, "r", encoding="utf-8") as ft:
        for src, tgt in clean_parallel_corpus(fs, ft, **kwargs):
            src_lines_out.append(src)
            tgt_lines_out.append(tgt)

    return src_lines_out, tgt_lines_out
