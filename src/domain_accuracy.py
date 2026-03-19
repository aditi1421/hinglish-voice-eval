"""Domain-specific accuracy analysis across evaluation results."""

from collections import Counter
from dataclasses import dataclass, field

from .tts_roundtrip import EvaluationResults


@dataclass
class DomainStats:
    """Aggregate statistics for a single domain."""

    domain: str
    num_cases: int = 0
    mean_wer: float = 0.0
    mean_domain_term_wer: float = 0.0
    domain_term_survival_rate: float = 0.0
    total_domain_terms: int = 0
    total_survived: int = 0
    total_missed: int = 0
    most_missed_terms: list[tuple[str, int]] = field(default_factory=list)
    substitution_count: int = 0
    deletion_count: int = 0
    insertion_count: int = 0


@dataclass
class DomainAnalysis:
    """Full domain accuracy analysis across all domains."""

    by_domain: dict[str, DomainStats] = field(default_factory=dict)
    overall: DomainStats = field(default_factory=lambda: DomainStats(domain="overall"))


def analyze_domain_accuracy(results: EvaluationResults) -> DomainAnalysis:
    """Compute domain-specific accuracy metrics from evaluation results."""
    analysis = DomainAnalysis()

    # Group results by domain
    by_domain: dict[str, list] = {}
    for r in results.results:
        by_domain.setdefault(r.domain, []).append(r)

    all_results = results.results

    # Compute per-domain stats
    for domain, domain_results in by_domain.items():
        stats = _compute_stats(domain, domain_results)
        analysis.by_domain[domain] = stats

    # Compute overall stats
    analysis.overall = _compute_stats("overall", all_results)

    return analysis


def _compute_stats(domain: str, results: list) -> DomainStats:
    """Compute aggregate stats for a set of results."""
    if not results:
        return DomainStats(domain=domain)

    n = len(results)
    mean_wer = sum(r.wer for r in results) / n
    mean_dt_wer = sum(r.domain_term_wer for r in results) / n

    total_survived = sum(len(r.survived_domain_terms) for r in results)
    total_missed = sum(len(r.missed_domain_terms) for r in results)
    total_terms = total_survived + total_missed
    survival_rate = total_survived / total_terms if total_terms > 0 else 1.0

    # Count most frequently missed terms
    missed_counter: Counter[str] = Counter()
    for r in results:
        for term in r.missed_domain_terms:
            missed_counter[term] += 1

    # Count error types
    subs = sum(len(r.error_details.get("substitutions", [])) for r in results)
    dels = sum(len(r.error_details.get("deletions", [])) for r in results)
    ins = sum(len(r.error_details.get("insertions", [])) for r in results)

    return DomainStats(
        domain=domain,
        num_cases=n,
        mean_wer=mean_wer,
        mean_domain_term_wer=mean_dt_wer,
        domain_term_survival_rate=survival_rate,
        total_domain_terms=total_terms,
        total_survived=total_survived,
        total_missed=total_missed,
        most_missed_terms=missed_counter.most_common(10),
        substitution_count=subs,
        deletion_count=dels,
        insertion_count=ins,
    )


def analyze_code_switch_errors(results: EvaluationResults) -> dict:
    """Analyze whether errors cluster at code-switch boundaries."""
    # Group results by code-switch density buckets
    low_cs: list[float] = []    # density < 0.3
    med_cs: list[float] = []    # 0.3 <= density < 0.5
    high_cs: list[float] = []   # density >= 0.5

    for r in results.results:
        if r.code_switch_density < 0.3:
            low_cs.append(r.wer)
        elif r.code_switch_density < 0.5:
            med_cs.append(r.wer)
        else:
            high_cs.append(r.wer)

    def _mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    return {
        "low_switch_density": {"count": len(low_cs), "mean_wer": _mean(low_cs)},
        "medium_switch_density": {"count": len(med_cs), "mean_wer": _mean(med_cs)},
        "high_switch_density": {"count": len(high_cs), "mean_wer": _mean(high_cs)},
    }
