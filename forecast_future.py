"""
Use the latest trained model under result/ to forecast future vehicle counts
and save average/min/max for 1 month, 6 months, and 1 year.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from utils.forecasting import (
    find_latest_run_dir,
    forecast_autoregressive_stats,
    load_checkpoint,
    save_forecast_json,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-root", type=Path, default=Path("result"), help="Folder containing run dirs")
    ap.add_argument("--run-dir", type=Path, default=None, help="Use a specific run dir instead of latest")
    ap.add_argument("--stride-seconds", type=int, default=300, help="Forecast roll-forward stride in seconds")
    ap.add_argument("--seed-clip", type=str, default=None, help="Seed clip stem, e.g. DJI_0030")
    args = ap.parse_args()

    run_dir = args.run_dir.resolve() if args.run_dir is not None else find_latest_run_dir(args.result_root.resolve())
    cfg, state = load_checkpoint(run_dir)

    durations = {
        "1_month": 30 * 24 * 3600,
        "6_months": 182 * 24 * 3600,
        "1_year": 365 * 24 * 3600,
    }
    out = forecast_autoregressive_stats(
        cfg=cfg,
        state_dict=state,
        durations_seconds=durations,
        stride_seconds=int(args.stride_seconds),
        seed_clip=args.seed_clip,
    )

    out_path = run_dir / "forecast_stats.json"
    save_forecast_json(out, out_path)
    print(f"[forecast] run_dir={run_dir}")
    print(f"[forecast] saved {out_path}")


if __name__ == "__main__":
    main()

