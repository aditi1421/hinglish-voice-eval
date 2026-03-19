"""Utility functions: WER calculation, text normalization, audio helpers."""

import re
import wave
from pathlib import Path

import jiwer


def normalize_text(text: str) -> str:
    """Normalize text for WER comparison.

    - Lowercase
    - Remove punctuation
    - Normalize whitespace
    - Normalize common abbreviations
    """
    text = text.lower()
    text = re.sub(r"[.,;:!?\"\'\(\)\[\]\{\}]", "", text)
    # Normalize number-related patterns
    text = re.sub(r"\brs\.?\s*", "rs ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate between reference and hypothesis.

    Returns a float between 0.0 (perfect) and 1.0+ (many errors).
    """
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)

    if not ref:
        return 0.0 if not hyp else 1.0

    output = jiwer.process_words(ref, hyp)
    return float(output.wer)


def compute_domain_term_wer(
    reference: str, hypothesis: str, domain_terms: list[str]
) -> tuple[float, list[str], list[str]]:
    """Compute WER specifically for domain terms.

    Returns:
        (domain_wer, survived_terms, missed_terms)
    """
    ref_lower = normalize_text(reference)
    hyp_lower = normalize_text(hypothesis)

    survived: list[str] = []
    missed: list[str] = []

    for term in domain_terms:
        term_norm = normalize_text(term)
        if term_norm in hyp_lower:
            survived.append(term)
        else:
            missed.append(term)

    total = len(domain_terms)
    if total == 0:
        return 0.0, survived, missed

    domain_wer = len(missed) / total
    return domain_wer, survived, missed


def classify_errors(
    reference: str, hypothesis: str
) -> dict[str, list[str]]:
    """Classify errors into substitutions, deletions, and insertions."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)

    if not ref:
        return {"substitutions": [], "deletions": [], "insertions": []}

    output = jiwer.process_words(ref, hyp)
    ref_words = ref.split()
    hyp_words = hyp.split()

    substitutions: list[str] = []
    deletions: list[str] = []
    insertions: list[str] = []

    for chunk in output.alignments[0]:
        if chunk.type == "substitute":
            for i in range(chunk.ref_end_idx - chunk.ref_start_idx):
                ref_idx = chunk.ref_start_idx + i
                hyp_idx = chunk.hyp_start_idx + i
                if ref_idx < len(ref_words) and hyp_idx < len(hyp_words):
                    substitutions.append(f"{ref_words[ref_idx]} → {hyp_words[hyp_idx]}")
        elif chunk.type == "delete":
            for i in range(chunk.ref_start_idx, chunk.ref_end_idx):
                if i < len(ref_words):
                    deletions.append(ref_words[i])
        elif chunk.type == "insert":
            for i in range(chunk.hyp_start_idx, chunk.hyp_end_idx):
                if i < len(hyp_words):
                    insertions.append(hyp_words[i])

    return {
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
    }


def get_audio_duration(audio_path: Path) -> float:
    """Get duration of a WAV file in seconds."""
    with wave.open(str(audio_path), "r") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / rate if rate > 0 else 0.0
