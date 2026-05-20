from __future__ import annotations

from typing import Any, Dict, List

# OpenAI Chat Completions `tools` format (function specs only).

OPENAI_TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_parking_lots",
            "description": "List DJI clips / parking JSON files available under LLM_data (manifest or glob).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "select_parking_lot",
            "description": "Select the active parking lot clip (e.g. DJI_0004). Must match an existing *_parking_lot_llm_5s.json file.",
            "parameters": {
                "type": "object",
                "properties": {"clip": {"type": "string", "description": "Clip id such as DJI_0004"}},
                "required": ["clip"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_session_state",
            "description": "Return current session: llm_data_dir, selected_clip, attached prediction run_dir if any.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_clip_summary",
            "description": "Load high-level statistics for one clip's 5s LLM JSON timeline (min/max/mean vehicle_count, time span).",
            "parameters": {
                "type": "object",
                "properties": {
                    "clip": {
                        "type": "string",
                        "description": "Optional clip id; defaults to selected clip",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_clip_timeseries",
            "description": "Return sampled timeline points (wall_datetime, sample_grid_s, vehicle_count) after optional filters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "clip": {"type": "string"},
                    "wall_datetime_from": {"type": "string"},
                    "wall_datetime_to": {"type": "string"},
                    "sample_grid_s_min": {"type": "number"},
                    "sample_grid_s_max": {"type": "number"},
                    "max_points": {"type": "integer", "description": "Cap rows returned (default 40, max 500)"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_clip_spatial_context",
            "description": (
                "Full spatial context for a clip from raw DLP data (scene + obstacles): "
                "bounds, obstacle type counts, sample coords. Complements the compact 'spatial' block in LLM_data JSON."
            ),
            "parameters": {
                "type": "object",
                "properties": {"clip": {"type": "string", "description": "Optional; defaults to selected clip"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_static_parking_compliance",
            "description": (
                "For 规范停放 / berth compliance: compares static vehicle obstacles in data/DJI_*_obstacles.json "
                "to berth polygons from dlp/parking_map.yml (in-slot vs overlapping vs exceeding polygon). "
                "Does NOT use LLM timeline per_slot flags; call when user asks about违停/压线/是否停在车位内."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "clip": {"type": "string", "description": "Optional; defaults to selected clip"},
                    "map_yml": {
                        "type": "string",
                        "description": "Optional path to parking map YAML; default dlp/parking_map.yml under repo",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "attach_prediction_run",
            "description": (
                "Attach a folder for test predictions (outputs go under repo temp/ by default). "
                "If test_predictions_llm.json is missing, runs predict.py (weights from model_pt/ when present). "
                "run_dir: omit or use 'auto'/'temp' for a new temp/predictions/run_<timestamp>/; "
                "'default' for stable temp/prediction_agent/; or any explicit path."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "run_dir": {
                        "type": "string",
                        "description": "Optional. Empty | auto | temp = new temp/predictions/run_*; default = temp/prediction_agent; else path (relative to repo root if not absolute).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_test_predictions_for_clip",
            "description": "Return meta + a capped list of test windows with forecast_horizon (actual vs pred) for the clip from the attached run.",
            "parameters": {
                "type": "object",
                "properties": {
                    "clip": {"type": "string"},
                    "max_samples": {"type": "integer"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_parking_operation_forecast",
            "description": (
                "Autoregressive operational forecast from parking_operation_forecast_llm.json in the attached run: "
                "near-term ~7 days (default stride 300s) and long-term ~90 days (default stride 1h) in simulated time, "
                "same seed clip. Not calendar/business-hour aware. Use after attach_prediction_run + predict."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string",
                        "description": (
                            "summary (default): meta + counts only; near_term_7d | long_term_3m: subsampled points; "
                            "both: both series subsampled."
                        ),
                    },
                    "max_points": {
                        "type": "integer",
                        "description": "When returning points, uniform subsample cap per series (default 120, max 2000).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_prediction_errors_for_clip",
            "description": "Aggregate signed/absolute errors over all forecast steps for this clip in the attached prediction JSON.",
            "parameters": {
                "type": "object",
                "properties": {"clip": {"type": "string"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "suggest_follow_up_actions",
            "description": "Rule-based next steps using summarize_prediction_errors_for_clip (no invented metrics).",
            "parameters": {
                "type": "object",
                "properties": {"clip": {"type": "string"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_analyze_parking_lots",
            "description": (
                "Run analyze_parking_lots logic on dataset/DJI_* timeseries_5s.csv: per-lot and overall stats for "
                "vehicle_count (and dynamic/static columns if present). Writes temp/parking_lot_summary_latest.json "
                "under the repo and returns summary numbers; use when the user asks for cross-lot CSV statistics."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset_root": {
                        "type": "string",
                        "description": "Optional path relative to repo root (default: dataset). Must stay under repo.",
                    },
                    "target_col": {
                        "type": "string",
                        "description": "CSV column for counts (default: vehicle_count).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_parking_tariff",
            "description": (
                "Beijing road-side parking tariff (class 1/2/3). Returns official rate table summary, "
                "session default zone, and policy hooks. Always call before quoting CNY rates."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "zone_key": {
                        "type": "string",
                        "description": "class_1 | class_2 | class_3 (optional; defaults to session)",
                    },
                    "vehicle_class": {"type": "string", "description": "small | large"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_pricing_zone",
            "description": "Set active pricing zone (class_1/2/3) and optional vehicle_class for revenue tools.",
            "parameters": {
                "type": "object",
                "properties": {
                    "zone_key": {"type": "string", "description": "class_1 | class_2 | class_3"},
                    "vehicle_class": {"type": "string", "description": "small | large"},
                },
                "required": ["zone_key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "estimate_clip_revenue",
            "description": (
                "Estimate daily/total revenue from LLM_data vehicle_count timeline using road-side tariff proxy. "
                "Optional compare_all_zones for class 1/2/3 side-by-side; include_prediction uses test_predictions_llm.json."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "clip": {"type": "string"},
                    "zone_key": {"type": "string"},
                    "vehicle_class": {"type": "string"},
                    "compare_all_zones": {"type": "boolean"},
                    "include_prediction": {"type": "boolean"},
                    "max_series_points": {"type": "integer"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "estimate_prediction_revenue",
            "description": "Revenue from test-set predicted vs actual vehicle_count for attached prediction run.",
            "parameters": {
                "type": "object",
                "properties": {
                    "clip": {"type": "string"},
                    "zone_key": {"type": "string"},
                    "compare_all_zones": {"type": "boolean"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "suggest_tariff_improvements",
            "description": (
                "Rule-based next-gen pricing / policy suggestions referencing Beijing tariff JSON "
                "(occupancy proxy + current zone). No invented rates."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "clip": {"type": "string"},
                    "zone_key": {"type": "string"},
                    "compare_all_zones": {"type": "boolean"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_agent_suggestions",
            "description": (
                "One-shot bundle for the operator dashboard: English bullets from suggest_follow_up_actions, "
                "a short Chinese compliance summary from analyze_static_parking_compliance (if clip resolvable), "
                "and compact per-lot rows from temp/parking_lot_summary_latest.json (timeseries_5s.csv analyze). "
                "No LLM; safe to call when the user asks for 'what should we do next' or a summary card."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "clip": {"type": "string", "description": "Optional; defaults to selected clip"},
                    "include_compliance": {
                        "type": "boolean",
                        "description": "Include berth compliance one-liner (default true).",
                    },
                    "max_csv_lots": {
                        "type": "integer",
                        "description": "Max CSV lot rows returned (default 24, max 120).",
                    },
                    "include_pricing": {
                        "type": "boolean",
                        "description": "Include revenue summary and tariff improvement bullets (default true).",
                    },
                    "compare_all_zones": {
                        "type": "boolean",
                        "description": "When include_pricing, compare class 1/2/3 revenue (default false).",
                    },
                },
                "required": [],
            },
        },
    },
]
