"""Typer CLI for running YAML-configured experiments and calibration reports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer

from spooning.analysis.calibration import report as calibration_report
from spooning.runner import ExperimentConfig, execute_experiment
from spooning.runtime import MLXClient
from spooning.sandbox import KillSwitch, SandboxRunner

app = typer.Typer(help="Spooning: a sleeping agent with a spoon budget.")


@app.command()
def run(
    config: Path = typer.Argument(..., exists=True, help="Path to experiment YAML config."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress per-episode output."),
) -> None:
    """Run an experiment defined by a YAML config file."""
    cfg = ExperimentConfig.from_yaml(config)
    client = MLXClient(cfg.base_model)
    runner = SandboxRunner()
    ks = KillSwitch(Path(cfg.db_path).parent / cfg.run_id / "run.kill")
    ks.install_signal_handlers()

    summary = execute_experiment(
        cfg, client=client, runner=runner, kill_switch=ks, verbose=not quiet
    )
    typer.echo(f"\nCompleted {cfg.run_id}: {len(summary['days'])} day(s), {len(summary['nights'])} night(s).")


@app.command()
def report(
    db_path: Path = typer.Argument(..., exists=True, help="Path to SQLite run DB."),
    run_id: str | None = typer.Option(None, "--run", help="Filter to a single run_id."),
    split: str = typer.Option("stream", "--split"),
    probe_only: bool = typer.Option(False, "--probe-only", help="Score forced probes only (Phase 2+)."),
) -> None:
    """Print the calibration report for a run DB."""
    decisions = ("forced",) if probe_only else ("take", "forced")
    r = calibration_report(db_path, run_id, split, decisions)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    typer.echo(f"Headline skill (mean over family x facet): {r['headline_skill']:.3f}\n")
    for key in ("facets", "success", "visible"):
        typer.echo(f"== {key} ==")
        typer.echo(r[key].round(3).to_string(index=False) if len(r[key]) else "(no data)")
        typer.echo("")


@app.command("list-configs")
def list_configs(configs_dir: Path = typer.Option(Path("configs"), "--dir")) -> None:
    """List available YAML experiment configs."""
    if not configs_dir.exists():
        typer.echo("No configs directory found.")
        return
    for p in sorted(configs_dir.glob("*.yaml")):
        typer.echo(str(p))


if __name__ == "__main__":
    app()
