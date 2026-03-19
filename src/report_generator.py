"""Auto-generate analysis report from evaluation results."""

from pathlib import Path

from .domain_accuracy import DomainAnalysis, DomainStats, analyze_code_switch_errors
from .tts_roundtrip import EvaluationResults


def generate_report(
    results: EvaluationResults,
    analysis: DomainAnalysis,
    output_path: Path,
) -> None:
    """Generate a Markdown analysis report."""
    cs_analysis = analyze_code_switch_errors(results)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    _w = lines.append

    _w("# Vāk-Parīkṣā — Evaluation Report\n")
    _w(f"**Provider:** {results.provider}  ")
    _w(f"**Dataset:** {results.dataset_name}  ")
    _w(f"**Total test cases:** {results.total_cases}\n")

    # Executive Summary
    _w("## Executive Summary\n")
    overall = analysis.overall
    legal = analysis.by_domain.get("legal")
    health = analysis.by_domain.get("healthcare")
    general = analysis.by_domain.get("general")

    _w(f"- Overall mean WER: **{overall.mean_wer:.1%}**")
    if general:
        _w(f"- General Hinglish baseline WER: **{general.mean_wer:.1%}**")
    if legal:
        _w(f"- Legal Hinglish WER: **{legal.mean_wer:.1%}**")
        if general:
            delta = legal.mean_wer - general.mean_wer
            _w(f"  - Delta from general baseline: **{delta:+.1%}**")
    if health:
        _w(f"- Healthcare Hinglish WER: **{health.mean_wer:.1%}**")
        if general:
            delta = health.mean_wer - general.mean_wer
            _w(f"  - Delta from general baseline: **{delta:+.1%}**")
    _w(f"- Domain term survival rate: **{overall.domain_term_survival_rate:.1%}**\n")

    # Results by Domain
    _w("## Results by Domain\n")
    for domain_name in ["general", "legal", "healthcare"]:
        stats = analysis.by_domain.get(domain_name)
        if not stats:
            continue
        _w(f"### {domain_name.title()}\n")
        _write_domain_table(lines, stats)
        _w("")

    # Domain Term Analysis
    _w("## Domain Term Analysis\n")
    for domain_name in ["legal", "healthcare"]:
        stats = analysis.by_domain.get(domain_name)
        if not stats or not stats.most_missed_terms:
            continue
        _w(f"### Most Frequently Failed {domain_name.title()} Terms\n")
        _w("| Term | Failure Count |")
        _w("|------|---------------|")
        for term, count in stats.most_missed_terms[:10]:
            _w(f"| {term} | {count} |")
        _w("")

    # Error Type Distribution
    _w("## Error Type Distribution\n")
    _w("| Domain | Substitutions | Deletions | Insertions |")
    _w("|--------|---------------|-----------|------------|")
    for domain_name in ["general", "legal", "healthcare", "overall"]:
        stats = analysis.by_domain.get(domain_name) if domain_name != "overall" else analysis.overall
        if not stats:
            continue
        _w(f"| {domain_name.title()} | {stats.substitution_count} | {stats.deletion_count} | {stats.insertion_count} |")
    _w("")

    # Code-Switch Analysis
    _w("## Code-Switch Point Analysis\n")
    for bucket, data in cs_analysis.items():
        label = bucket.replace("_", " ").title()
        _w(f"- **{label}**: {data['count']} cases, mean WER: {data['mean_wer']:.1%}")
    _w("")

    # Recommendations
    _w("## Recommendations\n")
    _w("1. **Domain-specific pronunciation dictionaries**: Add frequently failed terms to custom pronunciation lexicons.")
    _w("2. **Code-switch aware training**: Fine-tune models on real Hinglish code-switching data, especially at language boundaries.")
    _w("3. **Domain adaptation**: Create domain-specific voice AI profiles for legal and healthcare verticals.")
    _w("4. **Evaluation benchmarks**: Adopt this framework as a standard benchmark for Indian enterprise voice AI.\n")

    # Limitations
    _w("## Limitations\n")
    _w("- Dataset of 130 test cases is small; results are indicative, not statistically definitive.")
    _w("- Mock provider simulates but does not replicate real TTS/STT behavior.")
    _w("- Prosody analysis requires real (non-silent) audio from actual TTS providers.")
    _w("- Single evaluation run; production benchmarks should average over multiple runs.")
    _w("- Code-switch point annotations are approximate.\n")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def _write_domain_table(lines: list[str], stats: DomainStats) -> None:
    """Write a stats table for a domain."""
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Test cases | {stats.num_cases} |")
    lines.append(f"| Mean WER | {stats.mean_wer:.1%} |")
    lines.append(f"| Mean domain term WER | {stats.mean_domain_term_wer:.1%} |")
    lines.append(f"| Domain term survival rate | {stats.domain_term_survival_rate:.1%} |")
    lines.append(f"| Terms tested | {stats.total_domain_terms} |")
    lines.append(f"| Terms survived | {stats.total_survived} |")
    lines.append(f"| Terms missed | {stats.total_missed} |")
