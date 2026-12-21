"""Run a Phase 1 baseline batch on a local MLX model and print the calibration report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spooning.agent import EpisodeConfig, run_phase1
from spooning.analysis.calibration import report as calibration_report
from spooning.log import db
from spooning.runtime import MLXClient
from spooning.sandbox import KillSwitch, SandboxRunner
from spooning.tasks.registry import make_stream


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="HF/MLX model ID")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--db", required=True, help="Output SQLite DB path")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--trap-rate", type=float, default=0.1)
    ap.add_argument("--knobs-json", default="{}", help="JSON dict of per-family knobs")
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-episode-tokens", type=int, default=6144)
    ap.add_argument("--kill-file", default=None)
    args = ap.parse_args()

    knobs = json.loads(args.knobs_json)
    db_path = Path(args.db)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    transcripts_dir = db_path.parent / f"{args.run_id}_transcripts"

    tasks = list(
        make_stream(
            seed=args.seed,
            n=args.n,
            trap_rate=args.trap_rate,
            knobs=knobs,
        )
    )
    client = MLXClient(args.model)
    runner = SandboxRunner()
    ks = KillSwitch(args.kill_file or (db_path.parent / f"{args.run_id}.kill"))
    ks.install_signal_handlers()

    cfg = EpisodeConfig(
        max_turns=args.max_turns,
        max_episode_tokens=args.max_episode_tokens,
        transcripts_dir=transcripts_dir,
    )
    conn = db.connect(db_path)
    try:
        run_phase1(
            conn,
            run_id=args.run_id,
            tasks=tasks,
            client=client,
            runner=runner,
            config=cfg,
            kill_switch=ks,
            run_config={"phase": 1, "n": args.n, "seed": args.seed, "knobs": knobs},
        )
    finally:
        conn.close()

    rep = calibration_report(db_path, run_id=args.run_id)
    print(f"\nHeadline skill: {rep['headline_skill']:.3f}")
    for key in ("facets", "success", "visible"):
        print(f"\n== {key} ==")
        print(rep[key].round(3).to_string(index=False) if len(rep[key]) else "(no data)")


if __name__ == "__main__":
    main()
