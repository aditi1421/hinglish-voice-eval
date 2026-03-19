"""TTS → STT round-trip evaluation pipeline."""

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .dataset import Dataset, TestCase
from .providers.base import TTSSTTProvider
from .providers.mock_provider import MockProvider
from .utils import classify_errors, compute_domain_term_wer, compute_wer, get_audio_duration

logger = logging.getLogger(__name__)


@dataclass
class RoundTripResult:
    """Result of a single TTS→STT round-trip evaluation."""

    test_id: str
    domain: str
    difficulty: str
    original_text: str
    transcribed_text: str
    wer: float
    domain_term_wer: float
    survived_domain_terms: list[str]
    missed_domain_terms: list[str]
    error_details: dict[str, list[str]]
    audio_file: str
    audio_duration_sec: float
    code_switch_density: float = 0.0


@dataclass
class EvaluationResults:
    """Aggregate evaluation results across all test cases."""

    provider: str
    dataset_name: str
    total_cases: int
    results: list[RoundTripResult] = field(default_factory=list)

    def to_json(self, path: Path) -> None:
        """Save results to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "provider": self.provider,
            "dataset_name": self.dataset_name,
            "total_cases": self.total_cases,
            "results": [asdict(r) for r in self.results],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, path: Path) -> "EvaluationResults":
        """Load results from JSON."""
        with open(path) as f:
            data = json.load(f)
        results = [RoundTripResult(**r) for r in data["results"]]
        return cls(
            provider=data["provider"],
            dataset_name=data["dataset_name"],
            total_cases=data["total_cases"],
            results=results,
        )


def evaluate_single(
    case: TestCase,
    provider: TTSSTTProvider,
    output_dir: Path,
) -> RoundTripResult:
    """Run TTS→STT round-trip on a single test case."""
    audio_path = output_dir / "audio" / f"{case.id}.wav"

    # Step 1: TTS — text to audio
    provider.synthesize(case.text, audio_path)

    # Step 2: STT — audio back to text
    if isinstance(provider, MockProvider):
        transcribed = provider.transcribe(audio_path, original_text=case.text, domain_terms=case.domain_terms)
    else:
        transcribed = provider.transcribe(audio_path)

    # Step 3: Compute metrics
    wer = compute_wer(case.text, transcribed)
    domain_wer, survived, missed = compute_domain_term_wer(case.text, transcribed, case.domain_terms)
    errors = classify_errors(case.text, transcribed)

    # Code-switch density
    word_count = len(case.text.split())
    cs_density = len(case.code_switch_points) / word_count if word_count > 0 else 0.0

    # Audio duration
    duration = get_audio_duration(audio_path) if audio_path.exists() else 0.0

    return RoundTripResult(
        test_id=case.id,
        domain=case.domain,
        difficulty=case.difficulty,
        original_text=case.text,
        transcribed_text=transcribed,
        wer=wer,
        domain_term_wer=domain_wer,
        survived_domain_terms=survived,
        missed_domain_terms=missed,
        error_details=errors,
        audio_file=str(audio_path),
        audio_duration_sec=duration,
        code_switch_density=cs_density,
    )


def run_evaluation(
    dataset: Dataset,
    provider: TTSSTTProvider,
    output_dir: Path,
) -> EvaluationResults:
    """Run full TTS→STT evaluation on a dataset."""
    eval_results = EvaluationResults(
        provider=provider.name,
        dataset_name=dataset.name,
        total_cases=dataset.size,
    )

    for case in dataset.cases:
        try:
            result = evaluate_single(case, provider, output_dir)
            eval_results.results.append(result)
        except Exception:
            logger.exception(f"Failed to evaluate {case.id}")

    return eval_results
