from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


VEHICLE_OBSTACLE_TYPES = frozenset({"Car", "Medium Vehicle", "Bicycle"})


@dataclass(frozen=True)
class VehicleInSpace:
    obstacle_token: str
    obstacle_type: str
    is_in_space: bool
    is_exceeding_space: bool
    vehicle_corners_xy: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]
    space_corners_xy: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]


@dataclass(frozen=True)
class SpaceOccupancyResult:
    space_id: int
    is_occupied: bool
    vehicles: Tuple[VehicleInSpace, ...]


def _to_xy_tuples(poly_xy: np.ndarray) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    if poly_xy.shape != (4, 2):
        raise ValueError(f"Expected (4,2) polygon, got {poly_xy.shape}")
    return tuple((float(x), float(y)) for x, y in poly_xy)  # type: ignore[return-value]


def _vehicle_corners(center_xy: Sequence[float], size_lw: Sequence[float], heading: float) -> np.ndarray:
    """
    Obstacles/instances use:
      - coords: [x, y] (center)
      - size: [length, width]
      - heading: radians

    This matches `dlp/visualizer.py::_get_corners`.
    """
    length, width = float(size_lw[0]), float(size_lw[1])
    offsets = np.array(
        [
            [0.5, -0.5],
            [0.5, 0.5],
            [-0.5, 0.5],
            [-0.5, -0.5],
        ],
        dtype=np.float64,
    )
    offsets_scaled = offsets @ np.array([[length, 0.0], [0.0, width]], dtype=np.float64)

    adj_angle = math.pi - float(heading)
    c, s = math.cos(adj_angle), math.sin(adj_angle)
    rot_mat = np.array([[c, s], [-s, c]], dtype=np.float64)
    offsets_rotated = rot_mat @ offsets_scaled.T

    center = np.array([float(center_xy[0]), float(center_xy[1])], dtype=np.float64)
    return offsets_rotated.T + center


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _point_in_convex_quad(pt: np.ndarray, quad_xy: np.ndarray, eps: float = 1e-9) -> bool:
    """
    Robust enough for rectangles/quads created from the map.
    Accepts points on edges as inside.
    """
    if quad_xy.shape != (4, 2):
        raise ValueError(f"Expected quad (4,2), got {quad_xy.shape}")
    p = pt.astype(np.float64)
    q = quad_xy.astype(np.float64)

    prev_sign: Optional[int] = None
    for i in range(4):
        a = q[i]
        b = q[(i + 1) % 4]
        ab = b - a
        ap = p - a
        z = _cross2(ab, ap)
        if abs(z) <= eps:
            continue
        sign = 1 if z > 0 else -1
        if prev_sign is None:
            prev_sign = sign
        elif sign != prev_sign:
            return False
    return True


def _polygons_overlap_quick(a_xy: np.ndarray, b_xy: np.ndarray) -> bool:
    """
    Cheap overlap test for two quads:
      - any corner of A inside B
      - or any corner of B inside A

    This avoids heavy polygon intersection math while still being useful for occupancy.
    """
    for p in a_xy:
        if _point_in_convex_quad(p, b_xy):
            return True
    for p in b_xy:
        if _point_in_convex_quad(p, a_xy):
            return True
    return False


def _is_exceeding(vehicle_xy: np.ndarray, space_xy: np.ndarray) -> bool:
    """
    Define "exceeding the space" as: vehicle overlaps the space, but is not fully contained in it.
    """
    if not _polygons_overlap_quick(vehicle_xy, space_xy):
        return False
    return not all(_point_in_convex_quad(p, space_xy) for p in vehicle_xy)


def _best_overlapping_space_id(
    *,
    vehicle_xy: np.ndarray,
    spaces: Mapping[int, np.ndarray],
) -> Optional[int]:
    """
    If the vehicle overlaps multiple spaces, pick the closest-by-center space.
    """
    v_ctr = vehicle_xy.mean(axis=0)
    best: Optional[Tuple[float, int]] = None
    for sid, s_xy in spaces.items():
        if not _polygons_overlap_quick(vehicle_xy, s_xy):
            continue
        d = float(np.linalg.norm(s_xy.mean(axis=0) - v_ctr))
        if best is None or d < best[0]:
            best = (d, int(sid))
    return None if best is None else best[1]


@dataclass(frozen=True)
class VehicleSpaceRelation:
    obstacle_token: str
    obstacle_type: str
    vehicle_corners_xy: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]
    space_id: Optional[int]
    is_exceeding_space: bool


def relate_vehicles_to_spaces(
    *,
    obstacles: Mapping[str, Any],
    spaces: Mapping[int, np.ndarray],
    vehicle_types: Iterable[str] = VEHICLE_OBSTACLE_TYPES,
) -> Tuple[VehicleSpaceRelation, ...]:
    """
    For each vehicle obstacle, find an overlapping space_id (if any), and compute exceed flag for that space.
    """
    vehicle_type_set = set(vehicle_types)
    out: List[VehicleSpaceRelation] = []
    for tok, obs in obstacles.items():
        if obs.get("type") not in vehicle_type_set:
            continue
        if "coords" not in obs or "size" not in obs or "heading" not in obs:
            continue
        v_xy = _vehicle_corners(obs["coords"], obs["size"], float(obs["heading"]))
        sid = _best_overlapping_space_id(vehicle_xy=v_xy, spaces=spaces)
        exceeding = False
        if sid is not None:
            exceeding = _is_exceeding(v_xy, spaces[int(sid)])
        out.append(
            VehicleSpaceRelation(
                obstacle_token=str(tok),
                obstacle_type=str(obs.get("type") or ""),
                vehicle_corners_xy=_to_xy_tuples(v_xy),
                space_id=sid,
                is_exceeding_space=bool(exceeding),
            )
        )
    return tuple(out)


def get_space_occupancy(
    *,
    space_id: int,
    space_corners_xy: Sequence[Sequence[float]],
    obstacles: Mapping[str, Any],
    vehicle_types: Iterable[str] = VEHICLE_OBSTACLE_TYPES,
) -> SpaceOccupancyResult:
    """
    Compute current occupancy for ONE space from a `DJI_XXXX_obstacles.json`.

    Returns:
      - is_occupied: True if any vehicle overlaps the space
      - vehicles: all vehicles that overlap (with exceed flag)
    """
    space_xy = np.asarray(space_corners_xy, dtype=np.float64)
    if space_xy.shape != (4, 2):
        raise ValueError(f"space_corners_xy must be (4,2), got {space_xy.shape}")

    vehicle_type_set = set(vehicle_types)
    hits: List[VehicleInSpace] = []
    for tok, obs in obstacles.items():
        if obs.get("type") not in vehicle_type_set:
            continue
        if "coords" not in obs or "size" not in obs or "heading" not in obs:
            continue

        v_xy = _vehicle_corners(obs["coords"], obs["size"], float(obs["heading"]))
        is_in = _polygons_overlap_quick(v_xy, space_xy)
        if not is_in:
            continue
        hits.append(
            VehicleInSpace(
                obstacle_token=str(tok),
                obstacle_type=str(obs.get("type") or ""),
                is_in_space=True,
                is_exceeding_space=_is_exceeding(v_xy, space_xy),
                vehicle_corners_xy=_to_xy_tuples(v_xy),
                space_corners_xy=_to_xy_tuples(space_xy),
            )
        )

    return SpaceOccupancyResult(space_id=int(space_id), is_occupied=bool(hits), vehicles=tuple(hits))


def load_parking_spaces_from_map(map_yml_path: Path) -> Dict[int, np.ndarray]:
    """
    Load `dlp/parking_map.yml` and return {space_id -> corners (4,2)} in global ground coords.

    Space ids follow the visualizer: start from 1, increasing across declared areas.
    """
    import yaml
    from yaml.loader import SafeLoader

    with open(map_yml_path, encoding="utf-8") as f:
        map_data = yaml.load(f, Loader=SafeLoader)

    parking_areas = map_data["PARKING_AREAS"]
    spaces: Dict[int, np.ndarray] = {}
    idx = 0

    for area_name, area in parking_areas.items():
        bounds = area["bounds"]
        for sub in area["areas"]:
            shape = sub["shape"]
            coords = sub["coords"] if sub["coords"] else bounds
            rows, cols = int(shape[0]), int(shape[1])
            coords_xy = np.asarray(coords, dtype=np.float64)
            if coords_xy.shape != (4, 2):
                raise ValueError(f"Area {area_name} coords must be (4,2), got {coords_xy.shape}")

            # Match `dlp/visualizer.py::_divide_rect`
            left_x = np.linspace(coords_xy[0][0], coords_xy[3][0], rows + 1)
            left_y = np.linspace(coords_xy[0][1], coords_xy[3][1], rows + 1)
            right_x = np.linspace(coords_xy[1][0], coords_xy[2][0], rows + 1)
            right_y = np.linspace(coords_xy[1][1], coords_xy[2][1], rows + 1)

            points = np.zeros((rows + 1, cols + 1, 2), dtype=np.float64)
            for r in range(rows + 1):
                xs = np.linspace(left_x[r], right_x[r], cols + 1)
                ys = np.linspace(left_y[r], right_y[r], cols + 1)
                points[r] = np.stack([xs, ys], axis=1)

            for r in range(rows):
                for c in range(cols):
                    idx += 1
                    corners = np.array(
                        [
                            points[r][c],
                            points[r][c + 1],
                            points[r + 1][c + 1],
                            points[r + 1][c],
                        ],
                        dtype=np.float64,
                    )
                    spaces[idx] = corners

    return spaces


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_space_occupancy(
    *,
    space_id: int,
    map_yml_path: Path,
    obstacles: Mapping[str, Any],
    out_path: Optional[Path] = None,
    include_all_spaces: bool = True,
    include_all_vehicles: bool = False,
    title: Optional[str] = None,
) -> None:
    """
    Visualize one parking space occupancy + exceeding status.

    - Space polygon: thick blue outline.
    - Vehicles overlapping the space:
      - exceeding: red fill
      - inside: green fill
    - Optionally draw all spaces (light gray dashed) and/or all vehicle obstacles (very light gray).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    spaces = load_parking_spaces_from_map(map_yml_path)
    if space_id not in spaces:
        raise ValueError(f"space_id {space_id} not in map (valid: 1..{max(spaces)})")

    space_xy = spaces[int(space_id)]
    res = get_space_occupancy(space_id=int(space_id), space_corners_xy=space_xy, obstacles=obstacles)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=140)

    if include_all_spaces:
        for _, corners in spaces.items():
            ax.add_patch(
                patches.Polygon(
                    corners,
                    lw=0.5,
                    ls="--",
                    fill=False,
                    color="#b0b0b0",
                    alpha=0.45,
                )
            )

    if include_all_vehicles:
        for obs in obstacles.values():
            if obs.get("type") not in VEHICLE_OBSTACLE_TYPES:
                continue
            if "coords" not in obs or "size" not in obs or "heading" not in obs:
                continue
            v_xy = _vehicle_corners(obs["coords"], obs["size"], float(obs["heading"]))
            ax.add_patch(patches.Polygon(v_xy, linewidth=0.0, fill=True, color="#dddddd", alpha=0.20))

    # Target space
    ax.add_patch(patches.Polygon(space_xy, lw=2.0, fill=False, color="#1f77b4"))

    # Vehicles in this space
    for v in res.vehicles:
        v_xy = np.asarray(v.vehicle_corners_xy, dtype=np.float64)
        if v.is_exceeding_space:
            color = "#d62728"  # red
            alpha = 0.55
        else:
            color = "#2ca02c"  # green
            alpha = 0.45
        ax.add_patch(patches.Polygon(v_xy, linewidth=1.0, fill=True, color=color, alpha=alpha))
        center = v_xy.mean(axis=0)
        ax.text(center[0], center[1], v.obstacle_token[:6], fontsize=8, ha="center", va="center", color="#111111")

    # Legend
    handles = [
        patches.Patch(facecolor="none", edgecolor="#1f77b4", linewidth=2.0, label="Target space"),
        patches.Patch(facecolor="#2ca02c", edgecolor="none", alpha=0.45, label="Vehicle (in space)"),
        patches.Patch(facecolor="#d62728", edgecolor="none", alpha=0.55, label="Vehicle (exceeding)"),
    ]
    ax.legend(handles=handles, loc="lower right", framealpha=0.9)

    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, alpha=0.2)

    if title is None:
        title = f"Space {space_id} | occupied={res.is_occupied} | vehicles={len(res.vehicles)}"
    ax.set_title(title)

    # Zoom around the space
    pad = 8.0
    mn = space_xy.min(axis=0) - pad
    mx = space_xy.max(axis=0) + pad
    ax.set_xlim(float(mn[0]), float(mx[0]))
    ax.set_ylim(float(mn[1]), float(mx[1]))

    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
    plt.close(fig)


def plot_parking_lot_occupancy(
    *,
    stem: str,
    tsec: Optional[float],
    map_yml_path: Path,
    obstacles: Mapping[str, Any],
    out_path: Path,
    actual_count: Optional[float] = None,
    predicted_count: Optional[float] = None,
    title_suffix: str = "",
    render_dpi: int = 140,
    render_figsize: Tuple[float, float] = (7.6, 4.6),
) -> None:
    """
    Parking-lot scale rendering similar to `utils/dlp_render.py` output:
      - dashed parking space outlines
      - vehicles as filled rectangles
      - right-top text legend for Actual/Pred (optional)

    Colors:
      - normal vehicle: blue
      - exceeding vehicle: orange
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    spaces = load_parking_spaces_from_map(map_yml_path)
    rel = relate_vehicles_to_spaces(obstacles=obstacles, spaces=spaces)

    fig, ax = plt.subplots(figsize=render_figsize, dpi=int(render_dpi))

    # Parking lines
    for _, corners in spaces.items():
        ax.add_patch(patches.Polygon(corners, lw=0.5, ls="--", fill=False, color="#a0a0a0"))

    # Vehicles
    for r in rel:
        v_xy = np.asarray(r.vehicle_corners_xy, dtype=np.float64)
        if r.is_exceeding_space:
            color = "orange"
        else:
            color = "#1f77b4"  # matplotlib default blue
        ax.add_patch(patches.Polygon(v_xy, linewidth=0.0, fill=True, color=color))

    # Legend (parking-lot scale)
    legend_handles = [
        patches.Patch(facecolor="#1f77b4", edgecolor="none", label="Vehicle (in a space)"),
        patches.Patch(facecolor="orange", edgecolor="none", label="Vehicle (exceeding space)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", framealpha=0.9)

    # Legend text
    if actual_count is not None and predicted_count is not None:
        legend_text = f"Actual: {actual_count:.0f}\nPred: {predicted_count:.0f}"
        ax.text(
            0.985,
            0.965,
            legend_text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7", alpha=0.9),
        )

    ax.set_aspect("equal")
    ax.set_xlim(0, 140)
    ax.set_ylim(0, 80)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(False)

    if tsec is None:
        base_title = f"{stem}{title_suffix}"
    else:
        if actual_count is not None and predicted_count is not None:
            base_title = f"{stem}  t={tsec:.0f}s (test)  actual={actual_count:.0f}  pred={predicted_count:.2f}{title_suffix}"
        else:
            base_title = f"{stem}  t={tsec:.0f}s{title_suffix}"
    ax.set_title(base_title)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--obstacles", type=Path, default=Path("data/DJI_0001_obstacles.json"))
    ap.add_argument("--map-yml", type=Path, default=Path("dlp/parking_map.yml"))
    ap.add_argument("--space-id", type=int, default=1)
    ap.add_argument("--plot", action="store_true", help="Save a visualization PNG for this space")
    ap.add_argument("--out", type=Path, default=Path("result/space_occupancy.png"))
    ap.add_argument("--all-spaces", action="store_true", help="Plot all parking spaces as background")
    ap.add_argument("--all-vehicles", action="store_true", help="Plot all vehicle obstacles as background")
    ap.add_argument("--plot-lot", action="store_true", help="Save a parking-lot scale visualization PNG (like dlp_render)")
    ap.add_argument("--stem", type=str, default="DJI_0001")
    ap.add_argument("--tsec", type=float, default=None)
    ap.add_argument("--actual", type=float, default=None)
    ap.add_argument("--pred", type=float, default=None)
    ap.add_argument("--lot-out", type=Path, default=Path("result/parking_lot_occupancy.png"))
    args = ap.parse_args()

    obstacles = _load_json(args.obstacles)
    spaces = load_parking_spaces_from_map(args.map_yml)
    if args.space_id not in spaces:
        raise SystemExit(f"space_id {args.space_id} not in map (valid: 1..{max(spaces)})")

    res = get_space_occupancy(space_id=args.space_id, space_corners_xy=spaces[args.space_id], obstacles=obstacles)
    print(
        json.dumps(
            {
                "space_id": res.space_id,
                "is_occupied": res.is_occupied,
                "n_vehicles": len(res.vehicles),
                "vehicles": [
                    {"obstacle_token": v.obstacle_token, "type": v.obstacle_type, "is_exceeding_space": v.is_exceeding_space}
                    for v in res.vehicles
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    if args.plot:
        plot_space_occupancy(
            space_id=int(args.space_id),
            map_yml_path=args.map_yml,
            obstacles=obstacles,
            out_path=args.out,
            include_all_spaces=bool(args.all_spaces),
            include_all_vehicles=bool(args.all_vehicles),
        )
        print(f"[plot] saved {args.out.resolve()}")

    if args.plot_lot:
        plot_parking_lot_occupancy(
            stem=str(args.stem),
            tsec=(None if args.tsec is None else float(args.tsec)),
            map_yml_path=args.map_yml,
            obstacles=obstacles,
            out_path=args.lot_out,
            actual_count=(None if args.actual is None else float(args.actual)),
            predicted_count=(None if args.pred is None else float(args.pred)),
        )
        print(f"[plot-lot] saved {args.lot_out.resolve()}")


if __name__ == "__main__":
    _main()

