"""Tests for TTS→STT round-trip evaluation."""

import tempfile
from pathlib import Path

from src.dataset import TestCase, Dataset, load_dataset
from src.providers.mock_provider import MockProvider
from src.tts_roundtrip import evaluate_single, run_evaluation, EvaluationResults


def _make_test_case() -> TestCase:
    return TestCase(
        id="test_001",
        text="Section 482 ke under quash petition file ki hai",
        domain="legal",
        languages=["hi", "en"],
        domain_terms=["Section 482", "quash petition"],
        code_switch_points=[0, 3, 5],
        difficulty="medium",
        notes="Test case",
    )


def test_evaluate_single():
    case = _make_test_case()
    provider = MockProvider(seed=42)

    with tempfile.TemporaryDirectory() as tmpdir:
        result = evaluate_single(case, provider, Path(tmpdir))

        assert result.test_id == "test_001"
        assert result.domain == "legal"
        assert isinstance(result.wer, float)
        assert 0.0 <= result.wer <= 2.0
        assert isinstance(result.domain_term_wer, float)
        assert isinstance(result.transcribed_text, str)
        assert len(result.transcribed_text) > 0
        assert result.audio_file.endswith(".wav")


def test_evaluate_single_creates_audio():
    case = _make_test_case()
    provider = MockProvider(seed=42)

    with tempfile.TemporaryDirectory() as tmpdir:
        result = evaluate_single(case, provider, Path(tmpdir))
        audio_path = Path(result.audio_file)
        assert audio_path.exists()


def test_run_evaluation_on_small_dataset():
    cases = [
        TestCase(
            id=f"test_{i:03d}",
            text=f"Test case number {i} with some Hinglish text hai",
            domain="general",
            languages=["hi", "en"],
            domain_terms=["Hinglish"],
            code_switch_points=[5],
            difficulty="easy",
            notes="",
        )
        for i in range(5)
    ]
    ds = Dataset(name="test", cases=cases)
    provider = MockProvider(seed=42)

    with tempfile.TemporaryDirectory() as tmpdir:
        results = run_evaluation(ds, provider, Path(tmpdir))
        assert results.total_cases == 5
        assert len(results.results) == 5
        assert results.provider == "mock"


def test_results_json_roundtrip():
    case = _make_test_case()
    provider = MockProvider(seed=42)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        result = evaluate_single(case, provider, tmpdir_path)

        eval_results = EvaluationResults(
            provider="mock",
            dataset_name="test",
            total_cases=1,
            results=[result],
        )

        json_path = tmpdir_path / "results.json"
        eval_results.to_json(json_path)
        assert json_path.exists()

        loaded = EvaluationResults.from_json(json_path)
        assert loaded.provider == "mock"
        assert loaded.total_cases == 1
        assert len(loaded.results) == 1
        assert loaded.results[0].test_id == "test_001"


def test_full_legal_dataset_evaluation():
    """Run evaluation on the full legal dataset."""
    ds = load_dataset("legal")
    provider = MockProvider(seed=42)

    with tempfile.TemporaryDirectory() as tmpdir:
        results = run_evaluation(ds, provider, Path(tmpdir))
        assert len(results.results) == 50
        # WER should be > 0 (mock injects errors)
        wers = [r.wer for r in results.results]
        assert any(w > 0 for w in wers), "Expected some errors from mock provider"
