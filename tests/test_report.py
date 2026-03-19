"""Tests for report generation."""

import tempfile
from pathlib import Path

from src.dataset import load_dataset
from src.domain_accuracy import analyze_domain_accuracy
from src.providers.mock_provider import MockProvider
from src.report_generator import generate_report
from src.tts_roundtrip import run_evaluation


def test_generate_report():
    ds = load_dataset("all")
    provider = MockProvider(seed=42)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        results = run_evaluation(ds, provider, tmpdir_path)
        analysis = analyze_domain_accuracy(results)

        report_path = tmpdir_path / "report" / "analysis.md"
        generate_report(results, analysis, report_path)

        assert report_path.exists()
        content = report_path.read_text()

        # Check report contains key sections
        assert "Executive Summary" in content
        assert "Results by Domain" in content
        assert "Domain Term Analysis" in content
        assert "Code-Switch Point Analysis" in content
        assert "Recommendations" in content
        assert "Limitations" in content
        assert "mock" in content


def test_report_contains_metrics():
    ds = load_dataset("legal")
    provider = MockProvider(seed=42)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        results = run_evaluation(ds, provider, tmpdir_path)
        analysis = analyze_domain_accuracy(results)

        report_path = tmpdir_path / "analysis.md"
        generate_report(results, analysis, report_path)

        content = report_path.read_text()
        # Should contain percentage values
        assert "%" in content
