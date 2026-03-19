"""Tests for domain accuracy analysis."""

import tempfile
from pathlib import Path

from src.dataset import load_dataset
from src.domain_accuracy import analyze_code_switch_errors, analyze_domain_accuracy
from src.providers.mock_provider import MockProvider
from src.tts_roundtrip import run_evaluation


def _run_mock_eval(dataset_name: str = "all"):
    ds = load_dataset(dataset_name)
    provider = MockProvider(seed=42)
    with tempfile.TemporaryDirectory() as tmpdir:
        return run_evaluation(ds, provider, Path(tmpdir))


def test_analyze_domain_accuracy_all():
    results = _run_mock_eval("all")
    analysis = analyze_domain_accuracy(results)

    assert "legal" in analysis.by_domain
    assert "healthcare" in analysis.by_domain
    assert "general" in analysis.by_domain

    assert analysis.overall.num_cases == 130
    assert analysis.overall.mean_wer >= 0


def test_domain_stats_fields():
    results = _run_mock_eval("legal")
    analysis = analyze_domain_accuracy(results)

    legal = analysis.by_domain.get("legal")
    assert legal is not None
    assert legal.num_cases == 50
    assert 0 <= legal.mean_wer <= 1.0
    assert 0 <= legal.domain_term_survival_rate <= 1.0
    assert legal.total_domain_terms > 0


def test_code_switch_analysis():
    results = _run_mock_eval("all")
    cs = analyze_code_switch_errors(results)

    assert "low_switch_density" in cs
    assert "medium_switch_density" in cs
    assert "high_switch_density" in cs

    for bucket in cs.values():
        assert "count" in bucket
        assert "mean_wer" in bucket
        assert bucket["count"] >= 0


def test_most_missed_terms():
    results = _run_mock_eval("legal")
    analysis = analyze_domain_accuracy(results)

    legal = analysis.by_domain.get("legal")
    assert legal is not None
    # Most missed terms should be a list of (term, count) tuples
    for term, count in legal.most_missed_terms:
        assert isinstance(term, str)
        assert isinstance(count, int)
        assert count > 0
