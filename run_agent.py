#!/usr/bin/env python3
"""
Interactive parking-lot agent: OpenAI tool-calling over LLM_data + optional test_predictions_llm.json and parking_operation_forecast_llm.json.

Web dashboard (charts + chat) is the **default** (serves GUI_utils, opens browser). Use `--no-gui` for terminal REPL only.

Debug (PowerShell), using your Anaconda env Python:
  & E:/ananconda/envs/drlwork/python.exe run_agent.py
  & E:/ananconda/envs/drlwork/python.exe run_agent.py --no-gui

Or from repo root after `pip install -r requirements.txt`:
  python run_agent.py

Default model: DeepSeek-V4-Flash via OpenAI-compatible API (default base https://llmapi.paratera.com/v1).
Set DEEPSEEK_API_KEY (recommended) or OPENAI_API_KEY before running.
Use `--check-llm` to verify key / network / model without starting the GUI.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Repo root on sys.path for `agent_utils` / `skill_utils` (must run before local imports)
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agent_utils import AgentSession, ParkingLotAgent  # noqa: E402
from skill_utils.dispatch import run_tool  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Parking lot LLM agent (OpenAI + local JSON tools)")
    ap.add_argument(
        "--llm-data-dir",
        type=Path,
        default=Path("LLM_data"),
        help="Directory containing per-clip *_parking_lot_llm_5s.json (and optional llm_clips_manifest.json)",
    )
    ap.add_argument(
        "--model",
        type=str,
        default="DeepSeek-V4-Flash",
        help="Chat model id (default: DeepSeek-V4-Flash)",
    )
    ap.add_argument(
        "--api-base",
        type=str,
        default="https://llmapi.paratera.com/v1",
        help="OpenAI-compatible API base URL",
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Project root (default: directory containing run_agent.py)",
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="DLP data bundle root (default: <repo>/data)",
    )
    ap.add_argument(
        "--model-pt-dir",
        type=Path,
        default=None,
        help="Directory with best_model.pt or other .pt for auto predict (default: <repo>/model_pt)",
    )
    ap.add_argument(
        "--prediction-run-dir",
        type=Path,
        default=None,
        help=(
            "Pre-attach prediction folder. Default when omitted: <repo>/temp/prediction_agent "
            "(created if missing). Override with any path."
        ),
    )
    ap.add_argument(
        "--no-gui",
        action="store_true",
        help="Use terminal input() loop instead of the HTML dashboard (default is GUI).",
    )
    ap.add_argument(
        "--gui",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    ap.add_argument(
        "--gui-host",
        type=str,
        default="127.0.0.1",
        help="Bind address for the web dashboard (default 127.0.0.1)",
    )
    ap.add_argument("--gui-port", type=int, default=8765, help="Port for the web dashboard (default 8765)")
    ap.add_argument(
        "--gui-no-browser",
        action="store_true",
        help="Serve dashboard only; do not open a browser tab.",
    )
    ap.add_argument(
        "--check-llm",
        action="store_true",
        help="Send one minimal chat completion (no tools) and exit 0/1; use to debug API key, network, and model id.",
    )
    args = ap.parse_args()

    if not (os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")):
        print(
            "Missing API key. Set DEEPSEEK_API_KEY (recommended) or OPENAI_API_KEY, e.g.\n"
            "  PowerShell: $env:DEEPSEEK_API_KEY = 'sk-...'\n"
            "  cmd:        set DEEPSEEK_API_KEY=sk-...",
            file=sys.stderr,
        )
        raise SystemExit(1)

    llm_data_dir = args.llm_data_dir.resolve()
    if not llm_data_dir.is_dir():
        raise SystemExit(f"llm_data_dir not found: {llm_data_dir}")

    repo = Path(args.repo_root).resolve() if args.repo_root is not None else _ROOT
    data_dir = Path(args.data_dir).resolve() if args.data_dir is not None else (repo / "data").resolve()
    model_pt_dir = Path(args.model_pt_dir).resolve() if args.model_pt_dir is not None else (repo / "model_pt").resolve()
    session = AgentSession(
        llm_data_dir=llm_data_dir,
        repo_root=repo,
        data_dir=data_dir,
        model_pt_dir=model_pt_dir,
    )
    pred_dir_arg = args.prediction_run_dir
    if pred_dir_arg is None:
        pred_dir = (repo / "temp" / "prediction_agent").resolve()
    else:
        pred_dir = Path(pred_dir_arg)
        if not pred_dir.is_absolute():
            pred_dir = (repo / pred_dir).resolve()
        else:
            pred_dir = pred_dir.resolve()
    pred_dir.mkdir(parents=True, exist_ok=True)
    payload = run_tool(
        "attach_prediction_run",
        session,
        json.dumps({"run_dir": str(pred_dir)}),
    )
    meta = json.loads(payload)
    print(f"[init] prediction_run_dir={pred_dir}", flush=True)
    print(f"[init] attach_prediction_run -> {meta}", flush=True)

    api_base = str(args.api_base).strip()
    agent = ParkingLotAgent(session, model=args.model, base_url=api_base)

    print(
        f"[agent] model={args.model}  api_base={api_base or '(default client)'}\n"
        f"[agent] llm_data_dir={llm_data_dir}\n",
        flush=True,
    )

    if args.check_llm:
        try:
            snippet = agent.ping_llm()
            print(f"[check-llm] OK  model={args.model!r}  reply_snippet={snippet!r}", flush=True)
        except RuntimeError as e:
            print(f"[check-llm] FAILED\n{e}", file=sys.stderr, flush=True)
            raise SystemExit(1)
        return

    use_gui = not bool(args.no_gui)
    if args.gui:
        print("[agent] note: --gui is deprecated (GUI is now the default); you can omit it.\n", flush=True)

    if use_gui:
        from GUI_utils.server import launch_gui_server

        print(
            "[agent] Web dashboard (default): charts + chat. "
            "Use --no-gui for terminal only; --gui-no-browser to skip opening a tab.\n",
            flush=True,
        )
        print(
            "[agent] 提示：云端 LLM 已由本进程配置（与 `run_agent.py --check-llm` 相同链路）；"
            "尚未在浏览器中打开并完成首屏加载时，只是看板页面还不会发起轮询与 /api/chat，并非 LLM 未就绪。"
            "即将启动本地 HTTP 并（若未加 --gui-no-browser）自动打开浏览器。\n",
            flush=True,
        )
        launch_gui_server(
            agent=agent,
            session=session,
            host=str(args.gui_host).strip() or "127.0.0.1",
            port=int(args.gui_port),
            open_browser=not bool(args.gui_no_browser),
        )
        return

    print(
        "Commands: /quit to exit; /state to print session.\n"
        "Try: 列出停车场  then  选择 DJI_0004  then  摘要统计\n"
        "(Omit --no-gui next time to open the HTML dashboard by default.)\n",
        flush=True,
    )

    history: list[dict] = []

    while True:
        try:
            line = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[agent] bye.", flush=True)
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            break
        if line == "/state":
            print(json.loads(run_tool("get_session_state", session, "{}")), flush=True)
            continue

        reply = agent.run_user_turn(line, history)
        print(f"Agent> {reply}\n", flush=True)

        history.append({"role": "user", "content": line})
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
