from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

from utils.engine import build_model, select_device
from utils.postprocess import integerize_predictions
from utils.ts_dataset import fit_scalers_on_train


@dataclass(frozen=True)
class ForecastStats:
    mean: float
    min: float
    max: float
    n_steps: int


def find_latest_run_dir(result_root: Path) -> Path:
    if not result_root.is_dir():
        raise FileNotFoundError(f"result root not found: {result_root}")
    runs = [p for p in result_root.iterdir() if p.is_dir()]
    if not runs:
        raise FileNotFoundError(f"No run dirs under: {result_root}")
    # run dirs are timestamped like YYYYMMDD_HHMMSS, lexicographic max is latest
    runs_sorted = sorted(runs, key=lambda p: p.name)
    return runs_sorted[-1]


def load_checkpoint(run_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ckpt = run_dir / "best_model.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
    try:
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(ckpt, map_location="cpu")
    cfg = blob.get("config")
    state = blob.get("model")
    if not isinstance(cfg, dict) or not isinstance(state, dict):
        raise ValueError("Checkpoint must contain keys: config (dict), model (state_dict)")
    return cfg, state


def _read_last_rows(csv_path: Path, n: int) -> List[Dict[str, str]]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[-n:] if n > 0 else []


def pick_seed_clip(dataset_root: Path) -> Tuple[str, Path]:
    stems = sorted([p.name for p in dataset_root.glob("DJI_*") if (p / "timeseries_5s.csv").is_file()])
    if not stems:
        raise FileNotFoundError(f"No DJI clips found under {dataset_root}")
    stem = stems[-1]
    return stem, dataset_root / stem / "timeseries_5s.csv"


def build_seed_window(
    csv_path: Path,
    time_col: str,
    target_col: str,
    window: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rows = _read_last_rows(csv_path, window)
    if len(rows) < window:
        raise ValueError(f"Not enough rows for seed window: need {window}, got {len(rows)} from {csv_path}")
    t = np.array([float(r[time_col]) for r in rows], dtype=np.float64)
    c = np.array([float(r[target_col]) for r in rows], dtype=np.float64)
    return t, c


def _parse_wall_datetime(s: str) -> Optional[datetime]:
    s = (s or "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(s.replace(" ", "T", 1))
    except ValueError:
        return None


def _read_seed_rows(csv_path: Path, window: int) -> List[Dict[str, str]]:
    rows = _read_last_rows(csv_path, window)
    if len(rows) < window:
        raise ValueError(f"Not enough rows for seed window: need {window}, got {len(rows)} from {csv_path}")
    return rows


def _stream_stats_init() -> Tuple[int, float, float, float]:
    return 0, 0.0, float("inf"), float("-inf")  # n, sum, min, max


def _stream_stats_update(state: Tuple[int, float, float, float], x: float) -> Tuple[int, float, float, float]:
    n, s, mn, mx = state
    n2 = n + 1
    return n2, s + x, min(mn, x), max(mx, x)


def _stream_stats_finalize(state: Tuple[int, float, float, float]) -> ForecastStats:
    n, s, mn, mx = state
    if n == 0:
        return ForecastStats(mean=0.0, min=0.0, max=0.0, n_steps=0)
    return ForecastStats(mean=s / n, min=mn, max=mx, n_steps=n)


@torch.no_grad()
def forecast_autoregressive_stats(
    *,
    cfg: Dict[str, Any],
    state_dict: Dict[str, Any],
    durations_seconds: Dict[str, int],
    stride_seconds: int = 300,
    seed_clip: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Autoregressively predict future counts and compute mean/min/max over each duration.

    Notes:
    - Model was trained on 5 s sampling. For long horizons we use stride_seconds (default 300s)
      to keep runtime bounded. This is a coarse roll-forward.
    - Seed is taken from the last `window.size` rows of one clip's timeseries_5s.csv.
    """
    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    win_cfg = cfg["window"]
    window = int(win_cfg["size"])
    horizon = int(win_cfg["horizon"])
    if horizon != 1:
        raise ValueError("This forecaster currently supports horizon=1 only (one-step autoregression).")

    dataset_root = Path(data_cfg["dataset_root"]).resolve()
    time_col = str(data_cfg["time_column"])
    target_col = str(data_cfg["target_column"])

    # Fit scalers like training did
    time_scaler, count_scaler = fit_scalers_on_train(dataset_root, time_col, target_col)

    # Seed window from a single clip
    if seed_clip is None:
        stem, csv_path = pick_seed_clip(dataset_root)
    else:
        stem = seed_clip
        csv_path = dataset_root / stem / "timeseries_5s.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Seed clip timeseries not found: {csv_path}")
    t_win, c_win = build_seed_window(csv_path, time_col, target_col, window)

    n_features = int(bool(feat_cfg["use_time"])) + int(bool(feat_cfg["use_count_in_window"]))
    model = build_model(cfg, n_features, horizon)
    model.load_state_dict(state_dict)
    device = select_device(False)
    model = model.to(device)
    model.eval()

    # Postprocess config
    r_cfg = cfg.get("result", {})
    do_round = bool(r_cfg.get("round_predictions", True))
    round_mode = str(r_cfg.get("round_mode", "round"))
    clip_min = r_cfg.get("clip_min", 0)
    clip_min_f = float(clip_min) if clip_min is not None else None

    stride_seconds = max(int(stride_seconds), 1)

    # Feature builder
    def make_x(tw: np.ndarray, cw: np.ndarray) -> torch.Tensor:
        feats: List[np.ndarray] = []
        if bool(feat_cfg["use_time"]):
            feats.append(time_scaler.transform(tw).astype(np.float32))
        if bool(feat_cfg["use_count_in_window"]):
            feats.append(count_scaler.transform(cw).astype(np.float32))
        x = np.stack(feats, axis=-1)  # (T, F)
        return torch.from_numpy(x).unsqueeze(0).to(device)  # (1, T, F)

    # We will roll forward independently for each duration starting from the same seed.
    out: Dict[str, Any] = {
        "seed": {
            "clip": stem,
            "timeseries_csv": str(csv_path),
            "window": window,
            "stride_seconds": stride_seconds,
        },
        "durations": {},
    }

    for name, dur_s in durations_seconds.items():
        steps = int(dur_s // stride_seconds)
        tw = t_win.copy()
        cw = c_win.copy()
        st = _stream_stats_init()
        for _ in range(steps):
            x = make_x(tw, cw)
            pred = model(x).detach().cpu().numpy().reshape(-1)[0]
            if do_round:
                pred = float(integerize_predictions(np.array([pred]), mode=round_mode, clip_min=clip_min_f)[0])
            # advance window
            next_t = float(tw[-1] + stride_seconds)
            tw = np.concatenate([tw[1:], np.array([next_t], dtype=np.float64)])
            cw = np.concatenate([cw[1:], np.array([pred], dtype=np.float64)])
            st = _stream_stats_update(st, pred)

        fs = _stream_stats_finalize(st)
        out["durations"][name] = {
            "seconds": int(dur_s),
            "steps": fs.n_steps,
            "mean": float(fs.mean),
            "min": float(fs.min),
            "max": float(fs.max),
        }

    out["meta"] = {
        "note": "Forecast is autoregressive and uses coarse stride_seconds; it is not a calendar-aware model.",
        "model": cfg["model"]["name"],
        "target_column": target_col,
    }
    return out


def save_forecast_json(obj: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def subsample_points_uniform(items: List[Dict[str, Any]], max_n: int) -> List[Dict[str, Any]]:
    if len(items) <= max_n:
        return items
    if max_n <= 1:
        return [items[0]]
    idxs = [int(round(i * (len(items) - 1) / (max_n - 1))) for i in range(max_n)]
    return [items[i] for i in idxs]


@torch.no_grad()
def forecast_autoregressive_timeseries(
    *,
    cfg: Dict[str, Any],
    model: torch.nn.Module,
    device: torch.device,
    time_scaler,
    count_scaler,
    dataset_root: Path,
    duration_seconds: int,
    stride_seconds: int,
    seed_clip: Optional[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    One-step autoregressive roll-forward: same logic as forecast_autoregressive_stats but returns each step.
    horizon must be 1.
    """
    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    win_cfg = cfg["window"]
    window = int(win_cfg["size"])
    horizon = int(win_cfg["horizon"])
    if horizon != 1:
        raise ValueError("forecast_autoregressive_timeseries requires horizon=1")

    time_col = str(data_cfg["time_column"])
    target_col = str(data_cfg["target_column"])
    if seed_clip is None:
        stem, csv_path = pick_seed_clip(dataset_root)
    else:
        stem = seed_clip
        csv_path = dataset_root / stem / "timeseries_5s.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Seed clip timeseries not found: {csv_path}")

    seed_rows = _read_seed_rows(csv_path, window)
    t_win = np.array([float(r[time_col]) for r in seed_rows], dtype=np.float64)
    c_win = np.array([float(r[target_col]) for r in seed_rows], dtype=np.float64)
    t_seed_last = float(t_win[-1])
    base_wall = _parse_wall_datetime(seed_rows[-1].get("wall_datetime", "") or "")

    r_cfg = cfg.get("result", {})
    do_round = bool(r_cfg.get("round_predictions", True))
    round_mode = str(r_cfg.get("round_mode", "round"))
    clip_min = r_cfg.get("clip_min", 0)
    clip_min_f = float(clip_min) if clip_min is not None else None

    stride_seconds = max(int(stride_seconds), 1)
    steps = max(0, int(duration_seconds // stride_seconds))

    def make_x(tw: np.ndarray, cw: np.ndarray) -> torch.Tensor:
        feats: List[np.ndarray] = []
        if bool(feat_cfg["use_time"]):
            feats.append(time_scaler.transform(tw).astype(np.float32))
        if bool(feat_cfg["use_count_in_window"]):
            feats.append(count_scaler.transform(cw).astype(np.float32))
        x = np.stack(feats, axis=-1)
        return torch.from_numpy(x).unsqueeze(0).to(device)

    tw = t_win.copy()
    cw = c_win.copy()
    points: List[Dict[str, Any]] = []
    model.eval()
    for i in range(steps):
        x = make_x(tw, cw)
        pred = float(model(x).detach().cpu().numpy().reshape(-1)[0])
        if do_round:
            pred = float(integerize_predictions(np.array([pred]), mode=round_mode, clip_min=clip_min_f)[0])
        next_t = float(tw[-1] + stride_seconds)
        wall_iso: Optional[str] = None
        if base_wall is not None:
            wall_iso = (base_wall + timedelta(seconds=next_t - t_seed_last)).isoformat(sep=" ")
        points.append(
            {
                "step": i,
                "relative_time_end_s": next_t,
                "wall_datetime": wall_iso,
                "vehicle_count_pred": pred,
            }
        )
        tw = np.concatenate([tw[1:], np.array([next_t], dtype=np.float64)])
        cw = np.concatenate([cw[1:], np.array([pred], dtype=np.float64)])

    meta = {
        "seed_clip": stem,
        "timeseries_csv": str(csv_path),
        "window": window,
        "stride_seconds": stride_seconds,
        "duration_seconds_requested": int(duration_seconds),
        "n_steps": len(points),
        "t_seed_last_s": t_seed_last,
    }
    return points, meta


def build_parking_operation_forecast_llm_document(
    *,
    run_dir: Path,
    dataset_root: Path,
    cfg: Dict[str, Any],
    model: torch.nn.Module,
    device: torch.device,
    time_scaler,
    count_scaler,
    test_metrics: Optional[Dict[str, Any]] = None,
    seed_clip: Optional[str] = None,
    near_horizon_days: int = 7,
    far_horizon_days: int = 90,
    near_stride_seconds: int = 300,
    far_stride_seconds: int = 3600,
) -> Dict[str, Any]:
    """
    LLM-facing document: near-term 7d + long-term ~3 months autoregressive vehicle_count series.
    """
    win_cfg = cfg["window"]
    horizon = int(win_cfg["horizon"])
    if horizon != 1:
        return {
            "schema_version": "1.0",
            "kind": "parking_operation_forecast",
            "ok": False,
            "error": f"horizon={horizon} not supported; parking_operation_forecast requires horizon=1",
            "meta": {"run_dir": str(run_dir), "model": cfg.get("model", {}).get("name")},
        }

    near_sec = int(near_horizon_days) * 24 * 3600
    far_sec = int(far_horizon_days) * 24 * 3600

    near_points, near_meta = forecast_autoregressive_timeseries(
        cfg=cfg,
        model=model,
        device=device,
        time_scaler=time_scaler,
        count_scaler=count_scaler,
        dataset_root=dataset_root,
        duration_seconds=near_sec,
        stride_seconds=near_stride_seconds,
        seed_clip=seed_clip,
    )
    far_points, far_meta = forecast_autoregressive_timeseries(
        cfg=cfg,
        model=model,
        device=device,
        time_scaler=time_scaler,
        count_scaler=count_scaler,
        dataset_root=dataset_root,
        duration_seconds=far_sec,
        stride_seconds=far_stride_seconds,
        seed_clip=seed_clip,
    )

    total_slots_raw = cfg.get("result", {}).get("llm_total_slots")
    total_slots_i: Optional[int] = None
    if total_slots_raw is not None:
        try:
            ts = int(float(total_slots_raw))
            if ts > 0:
                total_slots_i = ts
        except (TypeError, ValueError):
            total_slots_i = None

    def _with_occ(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if total_slots_i is None or total_slots_i <= 0:
            return list(rows)
        out = []
        for r in rows:
            d = dict(r)
            vc = float(d["vehicle_count_pred"])
            d["occupancy_rate_pred"] = vc / float(total_slots_i)
            out.append(d)
        return out

    near_full = _with_occ(near_points)
    far_full = _with_occ(far_points)

    return {
        "schema_version": "1.0",
        "kind": "parking_operation_forecast",
        "ok": True,
        "meta": {
            "run_dir": str(run_dir),
            "dataset_root": str(dataset_root),
            "model_name": cfg.get("model", {}).get("name"),
            "window": int(win_cfg["size"]),
            "horizon": horizon,
            "test_metrics": test_metrics,
            "near_term": {
                "label": "near_term_7d",
                "horizon_days": int(near_horizon_days),
                "stride_seconds": int(near_stride_seconds),
                "seed": near_meta,
            },
            "long_term": {
                "label": "long_term_3m",
                "horizon_days": int(far_horizon_days),
                "stride_seconds": int(far_stride_seconds),
                "seed": far_meta,
            },
            "llm_total_slots": total_slots_i,
            "method": "autoregressive_one_step",
            "note": (
                "Coarse stride in simulated time; not calendar/business-hour aware. "
                "Same seed clip for both horizons. wall_datetime is extrapolated from the seed row when available."
            ),
        },
        "near_term_7d": {
            "duration_seconds": near_sec,
            "stride_seconds": int(near_stride_seconds),
            "n_points": len(near_full),
            "points": near_full,
        },
        "long_term_3m": {
            "duration_seconds": far_sec,
            "stride_seconds": int(far_stride_seconds),
            "n_points": len(far_full),
            "points": far_full,
        },
    }

