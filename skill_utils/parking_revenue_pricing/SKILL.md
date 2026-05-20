# Parking revenue & Beijing tariff (class 1/2/3)

Located under `skill_utils/parking_revenue_pricing/` (agent guidance for this repo).

## When to use

- User asks about 收入、收费、停车费、定价、一类/二类/三类地区、海淀区费率
- After `attach_prediction_run` when discussing predicted revenue

## Zone selection

- Valid `zone_key`: `class_1` | `class_2` | `class_3` (一类 / 二类 / 三类)
- **Default**: `class_1` unless user or GUI changed it via `set_pricing_zone`
- If user names a class, call `set_pricing_zone` before revenue tools
- For side-by-side comparison: `estimate_clip_revenue(compare_all_zones=true)` — GUI defaults this to **off**

## Tools (order)

1. `get_parking_tariff` — never quote CNY rates from memory
2. `set_pricing_zone` — when user switches region class
3. `estimate_clip_revenue` — historical daily revenue from LLM_data timeline
4. `estimate_prediction_revenue` — after predictions attached
5. `suggest_tariff_improvements` — policy-aware pricing ideas (no invented rates)
6. `get_agent_suggestions(include_pricing=true)` — dashboard bundle

## Disclaimers (always state briefly)

- Tariff file: `data/tariffs/beijing_road_parking.json`; official source URL in JSON
- `billing_mode`: road occupancy proxy — `vehicle_count` × hourly rate × sample interval, not municipal 15-minute session billing
