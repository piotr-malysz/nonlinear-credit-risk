from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, features, hazard, report, simulation


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


COLUMNS = features.LEVEL + features.EROSION + features.MATURITY + ["zombie", "debt_to_ebitda", "current_ratio"]


def _sample(args) -> pd.DataFrame:
    df, summary = data.repair(data.load_raw(data.download(Path(args.data))))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).T.reset_index().rename(columns={"index": "item", 0: "value"}).to_csv(out / "data_repair.csv", index=False)
    s = features.sample(features.build(df), COLUMNS)
    _log(f"sample: {len(s)} firm-years, {int(s.default_next_year.sum())} defaults, {s.firm.nunique()} firms")
    return s


def cmd_download(args) -> None:
    path = data.download(Path(args.data))
    _log(f"data at {path} (sha256 {data.sha256(path)[:12]})")


def cmd_empirical(args) -> None:
    out = Path(args.out)
    s = _sample(args)
    hazard.compare(s, args.last_train_year, reps=args.boot_scores).to_csv(out / "model_comparison.csv", index=False)
    pd.concat([hazard.nested_tests(s), hazard.nested_tests(s, year_effects=True)]).to_csv(out / "nested_tests.csv", index=False)
    _log("model comparison done")
    thresholds, profiles = hazard.threshold_table(s, args.boot, log=_log)
    thresholds.to_csv(out / "thresholds.csv", index=False)
    profiles.to_csv(out / "threshold_profiles.csv", index=False)
    hazard.effects(s).to_csv(out / "effects.csv", index=False)
    curves = {v: hazard.partial_dependence(s, v) for v in ("market_leverage", "cash_flow_coverage")}
    report.plot_pd_curves(curves, thresholds, out / "pd_curves.png")
    _log(f"wrote {out}")


def cmd_simulate(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = simulation.Firm()
    lev = simulation.leverage_grid(base, np.round(np.arange(0.30, 0.951, 0.05), 2), paths=args.paths)
    lev.to_csv(out / "simulation_leverage.csv", index=False)
    simulation.sweep(base, "short_term_share", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], paths=args.paths).to_csv(out / "simulation_short_term_share.csv", index=False)
    simulation.sweep(base, "asset_duration", [1, 2, 5, 10, 15, 20], paths=args.paths).to_csv(out / "simulation_duration.csv", index=False)
    grid = simulation.funding_grid(base, np.round(np.arange(0.4, 0.951, 0.05), 2), np.round(np.arange(0.1, 0.951, 0.1), 2), paths=args.paths // 2)
    grid.to_csv(out / "simulation_funding_grid.csv", index=False)
    report.plot_simulation(lev, grid, out / "simulation.png")
    _log(f"wrote {out}")


def cmd_summary(args) -> None:
    _log(f"wrote {report.write_summary(Path(args.out))}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="nlcredit", description="Nonlinear credit risk: thresholds, erosion and liquidity runs")
    parser.add_argument("--data", default=str(data.DEFAULT_PATH))
    parser.add_argument("--out", default="results")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download").set_defaults(func=cmd_download)
    p = sub.add_parser("empirical")
    p.add_argument("--boot", type=int, default=100)
    p.add_argument("--last-train-year", type=int, default=2011)
    p.add_argument("--boot-scores", type=int, default=500, help="firm-block bootstrap draws for out-of-sample score intervals")
    p.set_defaults(func=cmd_empirical)
    p = sub.add_parser("simulate")
    p.add_argument("--paths", type=int, default=20000)
    p.set_defaults(func=cmd_simulate)
    sub.add_parser("summary").set_defaults(func=cmd_summary)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
