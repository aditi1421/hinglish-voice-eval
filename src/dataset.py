"""Dataset loading and validation for test cases."""

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TestCase:
    """A single evaluation test case."""

    id: str
    text: str
    domain: str
    languages: list[str]
    domain_terms: list[str]
    code_switch_points: list[int]
    difficulty: str
    notes: str = ""


@dataclass
class Dataset:
    """Collection of test cases for a domain."""

    name: str
    cases: list[TestCase] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.cases)


DATA_DIR = Path(__file__).parent.parent / "data"

DATASET_FILES = {
    "legal": "legal_codeswitching.json",
    "healthcare": "healthcare_codeswitching.json",
    "general": "general_hinglish.json",
}


def load_dataset(name: str, data_dir: Path | None = None) -> Dataset:
    """Load a named dataset from JSON.

    Args:
        name: One of 'legal', 'healthcare', 'general', or 'all'.
        data_dir: Override the default data directory.
    """
    data_dir = data_dir or DATA_DIR

    if name == "all":
        return load_all_datasets(data_dir)

    if name not in DATASET_FILES:
        raise ValueError(f"Unknown dataset: {name}. Choose from: {list(DATASET_FILES.keys())} or 'all'")

    file_path = data_dir / DATASET_FILES[name]
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    with open(file_path) as f:
        raw = json.load(f)

    cases = [TestCase(**item) for item in raw]
    return Dataset(name=name, cases=cases)


def load_all_datasets(data_dir: Path | None = None) -> Dataset:
    """Load and merge all datasets."""
    data_dir = data_dir or DATA_DIR
    all_cases: list[TestCase] = []

    for name in DATASET_FILES:
        ds = load_dataset(name, data_dir)
        all_cases.extend(ds.cases)

    return Dataset(name="all", cases=all_cases)


def validate_dataset(dataset: Dataset) -> list[str]:
    """Validate dataset integrity. Returns list of issues found."""
    issues: list[str] = []
    seen_ids: set[str] = set()

    for case in dataset.cases:
        if case.id in seen_ids:
            issues.append(f"Duplicate ID: {case.id}")
        seen_ids.add(case.id)

        if not case.text.strip():
            issues.append(f"{case.id}: Empty text")

        if case.domain not in ("legal", "healthcare", "general"):
            issues.append(f"{case.id}: Invalid domain '{case.domain}'")

        if case.difficulty not in ("easy", "medium", "hard"):
            issues.append(f"{case.id}: Invalid difficulty '{case.difficulty}'")

        word_count = len(case.text.split())
        for idx in case.code_switch_points:
            if idx >= word_count:
                issues.append(f"{case.id}: Code switch point {idx} out of range (text has {word_count} words)")

    return issues
