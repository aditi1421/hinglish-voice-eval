"""Tests for utility functions."""

import struct
import tempfile
import wave
from pathlib import Path

import pytest

from src.utils import (
    classify_errors,
    compute_domain_term_wer,
    compute_wer,
    get_audio_duration,
    normalize_text,
)


class TestNormalizeText:
    def test_lowercase(self):
        assert normalize_text("Hello World") == "hello world"

    def test_remove_punctuation(self):
        assert normalize_text("hello, world!") == "hello world"

    def test_normalize_whitespace(self):
        assert normalize_text("hello   world") == "hello world"

    def test_strip(self):
        assert normalize_text("  hello  ") == "hello"

    def test_rs_normalization(self):
        result = normalize_text("Rs.5000")
        assert "rs" in result


class TestComputeWER:
    def test_perfect_match(self):
        assert compute_wer("hello world", "hello world") == 0.0

    def test_complete_mismatch(self):
        wer = compute_wer("hello world", "foo bar")
        assert wer == 1.0

    def test_partial_match(self):
        wer = compute_wer("the cat sat on the mat", "the cat on the mat")
        assert 0 < wer < 1

    def test_empty_reference(self):
        assert compute_wer("", "") == 0.0

    def test_empty_hypothesis(self):
        assert compute_wer("hello world", "") == 1.0

    def test_case_insensitive(self):
        assert compute_wer("Hello World", "hello world") == 0.0


class TestDomainTermWER:
    def test_all_terms_survived(self):
        wer, survived, missed = compute_domain_term_wer(
            "Section 482 quash petition",
            "Section 482 quash petition",
            ["Section 482", "quash petition"],
        )
        assert wer == 0.0
        assert len(survived) == 2
        assert len(missed) == 0

    def test_all_terms_missed(self):
        wer, survived, missed = compute_domain_term_wer(
            "Section 482 quash petition",
            "something completely different",
            ["Section 482", "quash petition"],
        )
        assert wer == 1.0
        assert len(survived) == 0
        assert len(missed) == 2

    def test_partial_survival(self):
        wer, survived, missed = compute_domain_term_wer(
            "bail application rejected",
            "bail application rejected",
            ["bail application", "prosecution"],
        )
        assert wer == 0.5
        assert "bail application" in survived
        assert "prosecution" in missed

    def test_no_domain_terms(self):
        wer, survived, missed = compute_domain_term_wer(
            "hello world", "hello world", []
        )
        assert wer == 0.0


class TestClassifyErrors:
    def test_no_errors(self):
        result = classify_errors("hello world", "hello world")
        assert result["substitutions"] == []
        assert result["deletions"] == []
        assert result["insertions"] == []

    def test_substitution(self):
        result = classify_errors("the cat sat", "the dog sat")
        assert len(result["substitutions"]) > 0

    def test_deletion(self):
        result = classify_errors("the big cat sat", "the cat sat")
        assert len(result["deletions"]) > 0

    def test_insertion(self):
        result = classify_errors("the cat sat", "the big cat sat")
        assert len(result["insertions"]) > 0

    def test_empty_reference(self):
        result = classify_errors("", "hello")
        assert isinstance(result, dict)


class TestAudioDuration:
    def test_wav_duration(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sample_rate = 16000
            n_samples = 16000  # 1 second
            with wave.open(f.name, "w") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(struct.pack(f"<{n_samples}h", *([0] * n_samples)))

            duration = get_audio_duration(Path(f.name))
            assert abs(duration - 1.0) < 0.01
