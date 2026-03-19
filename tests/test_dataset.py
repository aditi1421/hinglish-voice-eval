"""Tests for dataset loading and validation."""

from pathlib import Path

import pytest

from src.dataset import Dataset, TestCase, load_all_datasets, load_dataset, validate_dataset

DATA_DIR = Path(__file__).parent.parent / "data"


def test_load_legal_dataset():
    ds = load_dataset("legal", DATA_DIR)
    assert ds.name == "legal"
    assert ds.size == 50


def test_load_healthcare_dataset():
    ds = load_dataset("healthcare", DATA_DIR)
    assert ds.name == "healthcare"
    assert ds.size == 50


def test_load_general_dataset():
    ds = load_dataset("general", DATA_DIR)
    assert ds.name == "general"
    assert ds.size == 30


def test_load_all_datasets():
    ds = load_dataset("all", DATA_DIR)
    assert ds.name == "all"
    assert ds.size == 130


def test_unknown_dataset_raises():
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_dataset("nonexistent", DATA_DIR)


def test_validate_legal_dataset():
    ds = load_dataset("legal", DATA_DIR)
    issues = validate_dataset(ds)
    assert issues == [], f"Validation issues: {issues}"


def test_validate_healthcare_dataset():
    ds = load_dataset("healthcare", DATA_DIR)
    issues = validate_dataset(ds)
    assert issues == [], f"Validation issues: {issues}"


def test_validate_general_dataset():
    ds = load_dataset("general", DATA_DIR)
    issues = validate_dataset(ds)
    assert issues == [], f"Validation issues: {issues}"


def test_no_duplicate_ids():
    ds = load_dataset("all", DATA_DIR)
    ids = [c.id for c in ds.cases]
    assert len(ids) == len(set(ids)), f"Duplicate IDs found: {[x for x in ids if ids.count(x) > 1]}"


def test_all_cases_have_domain_terms():
    ds = load_dataset("all", DATA_DIR)
    for case in ds.cases:
        assert len(case.domain_terms) > 0, f"{case.id} has no domain terms"


def test_all_cases_have_text():
    ds = load_dataset("all", DATA_DIR)
    for case in ds.cases:
        assert len(case.text.strip()) > 0, f"{case.id} has empty text"


def test_test_case_fields():
    ds = load_dataset("legal", DATA_DIR)
    case = ds.cases[0]
    assert case.id == "legal_001"
    assert case.domain == "legal"
    assert "hi" in case.languages
    assert "en" in case.languages
    assert len(case.domain_terms) > 0
    assert case.difficulty in ("easy", "medium", "hard")
