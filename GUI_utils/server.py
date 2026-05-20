"""
Local HTTP server for the parking dashboard + agent chat (stdlib only).
Serves GUI_utils/static and proxies chat/forecast to ParkingLotAgent + run_tool.
"""

from __future__ import annotations

import json
import mimetypes
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Type

from skill_utils.dispatch import run_tool


def _static_dir() -> Path:
    return Path(__file__).resolve().parent / "static"


def _safe_file_under(root: Path, rel: str) -> Optional[Path]:
    rel = rel.lstrip("/").replace("\\", "/")
    if ".." in rel.split("/"):
        return None
    candidate = (root / rel).resolve()
    root_r = root.resolve()
    try:
        candidate.relative_to(root_r)
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def _make_handler(
    *,
    static_root: Path,
    agent: Any,
    session: Any,
    lock: threading.Lock,
    httpd_holder: Dict[str, Any],
) -> Type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
            try:
                line = fmt % args
            except (TypeError, ValueError):
                line = str(fmt)
            print(f"[gui] {self.address_string()} - {line}", flush=True)

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send(code, raw, "application/json; charset=utf-8")

        def _send_file(self, path: Path) -> None:
            ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            data = path.read_bytes()
            self._send(HTTPStatus.OK, data, ctype)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path or "/"

            if path == "/":
                idx = static_root / "index.html"
                if not idx.is_file():
                    self._send_json(500, {"ok": False, "error": "Missing index.html"})
                    return
                self._send_file(idx)
                return

            if path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return

            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                f = _safe_file_under(static_root, rel)
                if f is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self._send_file(f)
                return

            if path == "/api/session":
                with lock:
                    payload = json.loads(run_tool("get_session_state", session, "{}"))
                self._send_json(HTTPStatus.OK, payload)
                return

            if path == "/api/management_history":
                from skill_utils.management_history_store import load_history  # noqa: WPS433

                doc = load_history(session.repo_root)
                self._send_json(HTTPStatus.OK, {"ok": True, **doc})
                return

            if path == "/api/prediction_model_context":
                from .prediction_dashboard import build_prediction_model_context  # noqa: WPS433

                with lock:
                    payload = build_prediction_model_context(session.repo_root, session)
                self._send_json(HTTPStatus.OK, payload)
                return

            if path == "/api/forecast":
                qs = urllib.parse.parse_qs(parsed.query)
                section = (qs.get("section") or ["both"])[0]
                try:
                    max_points = int((qs.get("max_points") or ["200"])[0])
                except ValueError:
                    max_points = 200
                max_points = max(8, min(max_points, 2000))
                args = json.dumps({"section": section, "max_points": max_points})
                with lock:
                    payload = json.loads(run_tool("get_parking_operation_forecast", session, args))
                self._send_json(HTTPStatus.OK, payload)
                return

            if path == "/api/clip_summary":
                qs = urllib.parse.parse_qs(parsed.query)
                clip = (qs.get("clip") or [""])[0].strip()
                args = json.dumps({"clip": clip} if clip else {})
                with lock:
                    payload = json.loads(run_tool("load_clip_summary", session, args))
                self._send_json(HTTPStatus.OK, payload)
                return

            if path == "/api/clip_timeseries_chart":
                qs = urllib.parse.parse_qs(parsed.query)
                clip = (qs.get("clip") or [""])[0].strip()
                if not clip:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "query parameter clip is required"},
                    )
                    return
                try:
                    max_points = int((qs.get("max_points") or ["400"])[0])
                except ValueError:
                    max_points = 400
                max_points = max(10, min(max_points, 500))
                args = json.dumps({"clip": clip, "max_points": max_points})
                with lock:
                    payload = json.loads(run_tool("query_clip_timeseries", session, args))
                self._send_json(HTTPStatus.OK, payload)
                return

            if path == "/api/pricing_zone":
                with lock:
                    payload = json.loads(run_tool("get_parking_tariff", session, "{}"))
                self._send_json(HTTPStatus.OK, payload)
                return

            if path == "/api/revenue_estimate":
                qs = urllib.parse.parse_qs(parsed.query)
                clip = (qs.get("clip") or [""])[0].strip()
                zone_key = (qs.get("zone_key") or [""])[0].strip()
                vehicle_class = (qs.get("vehicle_class") or [""])[0].strip()
                compare_raw = (qs.get("compare_all_zones") or ["0"])[0].strip().lower()
                compare_all = compare_raw in ("1", "true", "yes", "on")
                try:
                    max_series = int((qs.get("max_series_points") or ["400"])[0])
                except ValueError:
                    max_series = 400
                max_series = max(10, min(max_series, 2000))
                args_obj: Dict[str, Any] = {
                    "compare_all_zones": compare_all,
                    "include_prediction": True,
                    "max_series_points": max_series,
                }
                if clip:
                    args_obj["clip"] = clip
                if zone_key:
                    args_obj["zone_key"] = zone_key
                if vehicle_class:
                    args_obj["vehicle_class"] = vehicle_class
                with lock:
                    payload = json.loads(
                        run_tool("estimate_clip_revenue", session, json.dumps(args_obj))
                    )
                self._send_json(HTTPStatus.OK, payload)
                return

            if path == "/api/parking_lot_summary":
                p = (session.repo_root / "temp" / "parking_lot_summary_latest.json").resolve()
                if not p.is_file():
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "ok": False,
                            "error": f"No summary yet: {p.name} missing. Run analyze from the card or ask the agent to call run_analyze_parking_lots.",
                        },
                    )
                    return
                try:
                    with open(p, encoding="utf-8") as f:
                        doc = json.load(f)
                except OSError as e:
                    self._send_json(HTTPStatus.OK, {"ok": False, "error": str(e)})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "path": str(p), "doc": doc})
                return

            if path == "/api/parking_geometry_suggestions":
                qs = urllib.parse.parse_qs(parsed.query)
                clip = (qs.get("clip") or [""])[0].strip()
                from .parking_geometry import (  # noqa: WPS433
                    max_llm_timeline_sample_grid_s,
                    max_test_relative_time_for_clip,
                    suggestions_for_clip,
                    try_load_test_predictions,
                    validate_clip_stem,
                )

                v = validate_clip_stem(clip)
                if not v:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "query parameter clip=DJI_xxxx is required"},
                    )
                    return
                with lock:
                    prd = session.prediction_run_dir
                    llm_dir = session.llm_data_dir
                doc = try_load_test_predictions(prd)

                max_test_t = max_test_relative_time_for_clip(doc, v)
                max_llm_sg = max_llm_timeline_sample_grid_s(llm_dir, v)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "clip": v,
                        "has_predictions": doc is not None,
                        "suggestions": suggestions_for_clip(doc, v, 12),
                        "max_relative_time_s_test": max_test_t,
                        "max_sample_grid_s_llm": max_llm_sg,
                    },
                )
                return

            if path == "/api/parking_geometry_viz.png":
                qs = urllib.parse.parse_qs(parsed.query)
                clip = (qs.get("clip") or [""])[0].strip()
                rs_raw = (qs.get("relative_time_s") or [""])[0].strip()
                relative_time_s = None
                if rs_raw != "":
                    try:
                        relative_time_s = float(rs_raw)
                    except ValueError:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"ok": False, "error": "relative_time_s must be a number"},
                        )
                        return

                from .parking_geometry import build_geometry_png  # noqa: WPS433

                with lock:
                    rr = session.repo_root
                    dd = session.data_dir or (rr / "data").resolve()
                    prd = session.prediction_run_dir
                png, err = build_geometry_png(
                    repo_root=rr,
                    data_dir=dd,
                    clip=clip,
                    relative_time_s=relative_time_s,
                    pred_run_dir=prd,
                )
                if err or not png:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": err or "PNG generation failed"},
                    )
                    return
                self._send(HTTPStatus.OK, png, "image/png")
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            post_path = parsed.path or ""

            if post_path == "/api/shutdown":
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "message": "正在关闭 Agent 服务…"},
                )

                def _stop_httpd() -> None:
                    httpd = httpd_holder.get("httpd")
                    if httpd is not None:
                        httpd.shutdown()

                threading.Thread(target=_stop_httpd, daemon=True).start()
                return

            if post_path == "/api/attach_prediction_run":
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    n = 0
                raw_body = self.rfile.read(n) if n > 0 else b"{}"
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                except json.JSONDecodeError:
                    body = {}
                if not isinstance(body, dict):
                    body = {}
                rd = body.get("run_dir", "default")
                rd = str(rd).strip() if rd is not None else "default"
                if not rd:
                    rd = "default"
                args = json.dumps({"run_dir": rd})
                try:
                    with lock:
                        payload = json.loads(run_tool("attach_prediction_run", session, args))
                except Exception as e:  # noqa: BLE001
                    self._send_json(HTTPStatus.OK, {"ok": False, "error": str(e)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return

            if post_path == "/api/set_pricing_zone":
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    n = 0
                raw_body = self.rfile.read(n) if n > 0 else b"{}"
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                except json.JSONDecodeError:
                    body = {}
                if not isinstance(body, dict):
                    body = {}
                args_obj = {
                    k: body.get(k)
                    for k in ("zone_key", "vehicle_class")
                    if body.get(k) is not None and str(body.get(k)).strip() != ""
                }
                if not args_obj.get("zone_key"):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "zone_key is required (class_1|class_2|class_3)"},
                    )
                    return
                try:
                    with lock:
                        payload = json.loads(
                            run_tool("set_pricing_zone", session, json.dumps(args_obj))
                        )
                except Exception as e:  # noqa: BLE001
                    self._send_json(HTTPStatus.OK, {"ok": False, "error": str(e)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return

            if post_path == "/api/management_history":
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    n = 0
                raw_body = self.rfile.read(n) if n > 0 else b"{}"
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                except json.JSONDecodeError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON"})
                    return
                if not isinstance(body, dict):
                    body = {}
                from skill_utils.management_history_store import save_history  # noqa: WPS433

                entries = body.get("entries")
                if entries is None:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "entries array required"},
                    )
                    return
                if not isinstance(entries, list):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "entries must be a list"},
                    )
                    return
                with lock:
                    out = save_history(session.repo_root, entries)
                self._send_json(HTTPStatus.OK, out)
                return

            if post_path == "/api/select_parking_lot":
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    n = 0
                raw_body = self.rfile.read(n) if n > 0 else b"{}"
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                except json.JSONDecodeError:
                    body = {}
                if not isinstance(body, dict):
                    body = {}
                clip = str(body.get("clip", "")).strip()
                args = json.dumps({"clip": clip})
                try:
                    with lock:
                        payload = json.loads(run_tool("select_parking_lot", session, args))
                except Exception as e:  # noqa: BLE001
                    self._send_json(HTTPStatus.OK, {"ok": False, "error": str(e)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return

            if post_path == "/api/run_parking_lot_analysis":
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    n = 0
                raw_body = self.rfile.read(n) if n > 0 else b"{}"
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                except json.JSONDecodeError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON"})
                    return
                if not isinstance(body, dict):
                    body = {}
                args = json.dumps(
                    {
                        k: body.get(k)
                        for k in ("dataset_root", "target_col")
                        if body.get(k) is not None and str(body.get(k)).strip() != ""
                    }
                )
                try:
                    with lock:
                        payload = json.loads(run_tool("run_analyze_parking_lots", session, args))
                except Exception as e:  # noqa: BLE001
                    self._send_json(HTTPStatus.OK, {"ok": False, "error": str(e)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return

            if post_path == "/api/management_suggestions":
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    n = 0
                raw_body = self.rfile.read(n) if n > 0 else b"{}"
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                except json.JSONDecodeError:
                    body = {}
                if not isinstance(body, dict):
                    body = {}
                clip = body.get("clip")
                args = json.dumps({"clip": clip} if clip else {})
                try:
                    with lock:
                        payload = json.loads(run_tool("suggest_follow_up_actions", session, args))
                except Exception as e:  # noqa: BLE001
                    self._send_json(HTTPStatus.OK, {"ok": False, "error": str(e)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return

            if post_path == "/api/agent_suggestions":
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    n = 0
                raw_body = self.rfile.read(n) if n > 0 else b"{}"
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                except json.JSONDecodeError:
                    body = {}
                if not isinstance(body, dict):
                    body = {}
                clip = body.get("clip")
                inc = body.get("include_compliance", True)
                if not isinstance(inc, bool):
                    inc = bool(inc)
                max_csv = body.get("max_csv_lots", 24)
                inc_price = body.get("include_pricing", True)
                if not isinstance(inc_price, bool):
                    inc_price = bool(inc_price)
                cmp_zones = body.get("compare_all_zones", False)
                if not isinstance(cmp_zones, bool):
                    cmp_zones = str(cmp_zones).lower() in ("1", "true", "yes", "on")
                args_obj: Dict[str, Any] = {
                    "include_compliance": inc,
                    "max_csv_lots": max_csv,
                    "include_pricing": inc_price,
                    "compare_all_zones": cmp_zones,
                }
                if clip:
                    args_obj["clip"] = clip
                args = json.dumps(args_obj)
                try:
                    with lock:
                        payload = json.loads(run_tool("get_agent_suggestions", session, args))
                except Exception as e:  # noqa: BLE001
                    self._send_json(HTTPStatus.OK, {"ok": False, "error": str(e)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return

            if post_path != "/api/chat":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = 0
            raw_body = self.rfile.read(n) if n > 0 else b"{}"
            try:
                data = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON"})
                return
            if not isinstance(data, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Body must be a JSON object"})
                return
            message = str(data.get("message", "")).strip()
            history = data.get("history")
            if not message:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "message is required"})
                return
            if history is not None and not isinstance(history, list):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "history must be a list"})
                return
            hist: list = []
            if history:
                for item in history:
                    if isinstance(item, dict) and item.get("role") in ("user", "assistant"):
                        hist.append({"role": item["role"], "content": str(item.get("content", ""))})
                if len(hist) > 64:
                    hist = hist[-64:]
            try:
                with lock:
                    reply = agent.run_user_turn(message, hist)
                    sess_out = json.loads(run_tool("get_session_state", session, "{}"))
            except Exception as e:  # noqa: BLE001
                self._send_json(HTTPStatus.OK, {"ok": False, "error": str(e)})
                return
            session_payload = sess_out.get("session") if isinstance(sess_out, dict) else None
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "reply": reply, "session": session_payload},
            )

    return Handler


def launch_gui_server(
    *,
    agent: Any,
    session: Any,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """
    Block until KeyboardInterrupt. Serves dashboard + POST /api/chat.
    """
    static_root = _static_dir()
    if not (static_root / "index.html").is_file():
        raise FileNotFoundError(f"GUI static files missing under {static_root}")

    lock = threading.Lock()
    httpd_holder: Dict[str, Any] = {}
    handler_cls = _make_handler(
        static_root=static_root,
        agent=agent,
        session=session,
        lock=lock,
        httpd_holder=httpd_holder,
    )
    server = ThreadingHTTPServer((host, port), handler_cls)
    httpd_holder["httpd"] = server
    url = f"http://{host}:{port}/"
    print(
        "[gui] 本地 HTTP 已监听。大模型在浏览器调用 /api/chat 时由本进程转发，与 --check-llm 使用同一客户端；"
        "打开下方地址并完成首屏加载后，页面上的图表与对话区才会开始访问本服务。",
        flush=True,
    )
    print(f"[gui] dashboard at {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[gui] shutting down.", flush=True)
    finally:
        server.shutdown()
        server.server_close()
        print(
            "[gui] HTTP server stopped. If the dashboard tab is still open, it will show a notice and may close; "
            "otherwise you can close the browser tab manually.",
            flush=True,
        )
