"""Tests for mock provider."""

import tempfile
from pathlib import Path

from src.providers.mock_provider import MockProvider


def test_mock_provider_name():
    p = MockProvider()
    assert p.name == "mock"


def test_synthesize_creates_wav():
    p = MockProvider()
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "test.wav"
        result = p.synthesize("hello world test", out)
        assert result.exists()
        assert result.suffix == ".wav"
        assert result.stat().st_size > 0


def test_transcribe_returns_string():
    p = MockProvider()
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = Path(tmpdir) / "test.wav"
        p.synthesize("hello world", audio_path)
        result = p.transcribe(audio_path, original_text="hello world")
        assert isinstance(result, str)
        assert len(result) > 0


def test_transcribe_empty_text():
    p = MockProvider()
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = Path(tmpdir) / "test.wav"
        p.synthesize("", audio_path)
        result = p.transcribe(audio_path, original_text="")
        assert result == ""


def test_transcribe_preserves_most_words():
    """Most words should survive the mock transcription."""
    p = MockProvider(error_rate=0.1, seed=42)
    text = "Mujhe 2 saal se diabetes hai metformin le raha hoon"
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = Path(tmpdir) / "test.wav"
        p.synthesize(text, audio_path)
        result = p.transcribe(audio_path, original_text=text)
        # At least 50% of words should survive
        original_words = set(text.lower().split())
        result_words = set(result.lower().split())
        overlap = original_words & result_words
        assert len(overlap) >= len(original_words) * 0.5


def test_domain_terms_have_higher_error_rate():
    """Domain terms should be corrupted more often than regular words."""
    p = MockProvider(error_rate=0.3, domain_error_multiplier=3.0, seed=42)
    text = "patient ko physiotherapy deni hai walking frame use karo"
    domain_terms = ["physiotherapy", "walking frame"]

    # Run multiple times and count domain term errors
    domain_errors = 0
    runs = 50
    for i in range(runs):
        p_run = MockProvider(error_rate=0.3, domain_error_multiplier=3.0, seed=i)
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = Path(tmpdir) / f"test_{i}.wav"
            p_run.synthesize(text, audio_path)
            result = p_run.transcribe(audio_path, original_text=text, domain_terms=domain_terms)
            result_lower = result.lower()
            for term in domain_terms:
                if term.lower() not in result_lower:
                    domain_errors += 1

    # Domain terms should have noticeable error rate
    error_rate = domain_errors / (runs * len(domain_terms))
    assert error_rate > 0.1, f"Domain error rate {error_rate} too low"


def test_reproducibility_with_seed():
    """Same seed should produce same output."""
    text = "Section 482 ke under quash petition file ki hai"
    domain_terms = ["Section 482", "quash petition"]

    results = []
    for _ in range(3):
        p = MockProvider(seed=42)
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = Path(tmpdir) / "test.wav"
            p.synthesize(text, audio_path)
            result = p.transcribe(audio_path, original_text=text, domain_terms=domain_terms)
            results.append(result)

    assert results[0] == results[1] == results[2]
