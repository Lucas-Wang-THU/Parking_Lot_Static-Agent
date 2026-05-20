from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

from agent_utils.prompts import SYSTEM_PROMPT
from agent_utils.session import AgentSession
from skill_utils.dispatch import run_tool
from skill_utils.schemas import OPENAI_TOOL_SPECS


def _assistant_message_to_dict(msg: Any) -> Dict[str, Any]:
    """Serialize SDK assistant message for the next chat.completions request."""
    d: Dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
    if getattr(msg, "tool_calls", None):
        d["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "{}",
                },
            }
            for tc in msg.tool_calls
        ]
    return d


class ParkingLotAgent:
    """
    Thin OpenAI Chat Completions wrapper with function-calling loop over skill_utils tools.
    """

    def __init__(
        self,
        session: AgentSession,
        *,
        model: str = "DeepSeek-V4-Flash",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        client: Any = None,
    ):
        self.session = session
        self.model = model
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as e:
                raise ImportError(
                    "Install the OpenAI SDK: pip install -r requirements.txt"
                ) from e
            key = api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
            if not key:
                raise ValueError(
                    "No API key: set DEEPSEEK_API_KEY or OPENAI_API_KEY, or pass api_key= to ParkingLotAgent."
                )
            bu = (str(base_url).strip() if base_url else "") or "https://llmapi.paratera.com/v1"
            self._api_base = bu
            self._client = OpenAI(api_key=key, base_url=bu)
        else:
            self._api_base = (str(base_url).strip() if base_url else "") or "(injected OpenAI client)"
            self._client = client

    @property
    def tools(self) -> List[Dict[str, Any]]:
        return list(OPENAI_TOOL_SPECS)

    def _format_llm_error(self, exc: BaseException) -> str:
        """Human-readable reason for chat.completions failures (for GUI / CLI)."""
        try:
            from openai import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError
        except ImportError:
            return f"LLM 请求异常: {exc!s}"

        base = f"api_base={self._api_base!r}  model={self.model!r}"

        if isinstance(exc, AuthenticationError):
            return (
                "LLM 鉴权失败：请确认 DEEPSEEK_API_KEY / OPENAI_API_KEY 与当前网关一致且未过期。"
                f" ({base}) 原始错误: {exc!s}"
            )
        if isinstance(exc, APIConnectionError):
            return (
                "无法连接 LLM 服务（网络层）：请检查本机网络、VPN、系统代理、防火墙，以及 --api-base 是否可在浏览器外访问。"
                f" ({base}) 原始错误: {exc!s}"
            )
        if isinstance(exc, RateLimitError):
            return f"LLM 限流或配额不足：{exc!s}  ({base})"
        if isinstance(exc, APIStatusError):
            body = ""
            try:
                if exc.response is not None:
                    t = exc.response.text
                    if t and t.strip():
                        body = f" 上游响应片段: {t.strip()[:500]}"
            except Exception:
                pass
            return (
                f"LLM 返回 HTTP {exc.status_code}：常见原因包括模型名在该网关不存在、Key 无权访问该模型、或上游故障。"
                f" ({base}){body} 原始错误: {exc!s}"
            )
        return f"LLM 请求异常: {exc!s}  ({base})"

    def ping_llm(self) -> str:
        """Minimal completion to verify key, transport, and model id (no tools)."""
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "."}],
                max_tokens=1,
            )
        except Exception as e:
            raise RuntimeError(self._format_llm_error(e)) from e
        return (resp.choices[0].message.content or "").strip()

    def run_user_turn(self, user_text: str, history: Optional[Sequence[Dict[str, Any]]] = None) -> str:
        messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(dict(m) for m in history)
        messages.append({"role": "user", "content": user_text})

        max_tool_rounds = 12
        for _ in range(max_tool_rounds):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self.tools,
                    tool_choice="auto",
                )
            except Exception as e:
                raise RuntimeError(self._format_llm_error(e)) from e
            choice = resp.choices[0]
            msg = choice.message

            if getattr(msg, "tool_calls", None):
                messages.append(_assistant_message_to_dict(msg))
                for tc in msg.tool_calls:
                    name = tc.function.name
                    payload = run_tool(name, self.session, tc.function.arguments or "{}")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": payload,
                        }
                    )
                continue

            return (msg.content or "").strip()

        return "[agent] Exceeded maximum tool-call rounds; last tool results are in context."
