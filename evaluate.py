"""Vāk-Parīkṣā: Main evaluation CLI.

Usage:
    python evaluate.py --provider mock --dataset all --output results/
    python evaluate.py --provider mock --dataset legal --output results/
    python evaluate.py --provider cartesia --dataset healthcare --output results/
"""

import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from src.dataset import load_dataset, validate_dataset
from src.domain_accuracy import analyze_code_switch_errors, analyze_domain_accuracy
from src.providers.mock_provider import MockProvider
from src.report_generator import generate_report
from src.tts_roundtrip import run_evaluation

app = typer.Typer(help="Vāk-Parīkṣā: Indian Code-Switching Voice AI Evaluation")
console = Console()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _get_provider(name: str):
    """Instantiate a provider by name."""
    if name == "mock":
        return MockProvider()
    elif name == "cartesia":
        from src.providers.cartesia_provider import CartesiaProvider
        return CartesiaProvider()
    elif name == "deepgram":
        from src.providers.deepgram_provider import DeepgramProvider
        return DeepgramProvider()
    elif name.startswith("whisper"):
        from src.providers.whisper_provider import WhisperProvider
        # Support whisper-base, whisper-large-v3, etc.
        model_size = name.split("-", 1)[1] if "-" in name else "large-v3"
        return WhisperProvider(model_size=model_size)
    else:
        raise typer.BadParameter(f"Unknown provider: {name}. Choose 'mock', 'cartesia', 'deepgram', or 'whisper-large-v3'.")


@app.command()
def run(
    provider: str = typer.Option("mock", help="Provider to use: 'mock' or 'cartesia'"),
    dataset: str = typer.Option("all", help="Dataset: 'legal', 'healthcare', 'general', or 'all'"),
    output: str = typer.Option("results", help="Output directory for results"),
    report: bool = typer.Option(True, help="Generate analysis report"),
) -> None:
    """Run the TTS→STT round-trip evaluation."""
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    console.print(f"\n[bold]Vāk-Parīkṣā[/bold] — Loading '{dataset}' dataset...")
    ds = load_dataset(dataset)
    console.print(f"  Loaded {ds.size} test cases\n")

    # Validate
    issues = validate_dataset(ds)
    if issues:
        console.print("[yellow]Validation warnings:[/yellow]")
        for issue in issues:
            console.print(f"  ⚠ {issue}")
        console.print()

    # Init provider
    prov = _get_provider(provider)
    console.print(f"[bold]Provider:[/bold] {prov.name}\n")

    # Run evaluation
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task(f"Evaluating {ds.size} cases...", total=None)
        results = run_evaluation(ds, prov, output_dir)
        progress.update(task, completed=True)

    # Save raw results
    results_path = output_dir / f"results_{dataset}_{provider}.json"
    results.to_json(results_path)
    console.print(f"\n[green]Results saved:[/green] {results_path}")

    # Domain analysis
    analysis = analyze_domain_accuracy(results)
    cs_analysis = analyze_code_switch_errors(results)

    # Print summary table
    table = Table(title="Evaluation Summary")
    table.add_column("Domain", style="cyan")
    table.add_column("Cases", justify="right")
    table.add_column("Mean WER", justify="right")
    table.add_column("Domain Term WER", justify="right")
    table.add_column("Term Survival", justify="right")

    for domain_name in ["general", "legal", "healthcare"]:
        stats = analysis.by_domain.get(domain_name)
        if stats:
            table.add_row(
                domain_name.title(),
                str(stats.num_cases),
                f"{stats.mean_wer:.1%}",
                f"{stats.mean_domain_term_wer:.1%}",
                f"{stats.domain_term_survival_rate:.1%}",
            )

    table.add_row(
        "[bold]Overall[/bold]",
        str(analysis.overall.num_cases),
        f"[bold]{analysis.overall.mean_wer:.1%}[/bold]",
        f"[bold]{analysis.overall.mean_domain_term_wer:.1%}[/bold]",
        f"[bold]{analysis.overall.domain_term_survival_rate:.1%}[/bold]",
        style="bold",
    )
    console.print()
    console.print(table)

    # Code-switch analysis
    console.print("\n[bold]Code-Switch Density vs WER:[/bold]")
    for bucket, data in cs_analysis.items():
        label = bucket.replace("_", " ").title()
        console.print(f"  {label}: {data['count']} cases, mean WER: {data['mean_wer']:.1%}")

    # Generate report
    if report:
        report_path = output_dir.parent / "report" / "analysis.md"
        generate_report(results, analysis, report_path)
        console.print(f"\n[green]Report saved:[/green] {report_path}")

    console.print("\n[bold green]Evaluation complete.[/bold green]\n")


if __name__ == "__main__":
    app()
