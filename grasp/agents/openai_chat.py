"""
OpenAIChatAgent — a minimal OpenAI-compatible chat agent with no third-party
dependencies (uses the standard library ``urllib``).

It targets any endpoint exposing ``POST {base_url}/chat/completions`` — OpenAI,
a self-hosted vLLM/llama.cpp server, LiteLLM proxy, etc. This is the agent
behind the ``local`` backend preset used by the quickstart.

The GRASP loop records agent turns with role ``"agent"``; this client maps that
to ``"assistant"`` on the wire so any chat model understands the transcript.
"""

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from ..agent import AgentClient
from ..usage import UsageLedger

_ROLE_MAP = {"agent": "assistant"}


class OpenAIChatAgent(AgentClient):
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 120.0,
        usage_ledger: Optional[UsageLedger] = None,
        usage_role: str = "target",
        **extra: Any,
    ) -> None:
        super().__init__()
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = int(max_tokens)
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        self.usage_ledger = usage_ledger
        self.usage_role = usage_role
        self.timeout = timeout
        self.extra = extra  # passed through into the request body

    def _messages(self, history: List[dict]) -> List[Dict[str, str]]:
        out = []
        for m in history:
            role = m.get("role", "user")
            out.append({"role": _ROLE_MAP.get(role, role),
                        "content": str(m.get("content", "") or "")})
        return out

    def inference(self, history: List[dict], tools=None) -> str:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(history),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        body.update(self.extra)
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        ledger = self.usage_ledger
        started = time.time()
        event = {
            "phase": ledger.phase if ledger is not None else None,
            "role": self.usage_role, "model": body["model"],
            "max_tokens": body["max_tokens"], "started_at_unix": started,
            "http_status": None, "response_id": None, "usage": {},
            "finish_reason": None, "error_type": None,
        }
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                event["http_status"] = resp.status
                payload = json.loads(resp.read().decode("utf-8"))
            event["response_id"] = payload.get("id")
            usage = payload.get("usage") or {}
            event["usage"] = {k: usage[k] for k in
                              ("prompt_tokens", "completion_tokens", "total_tokens")
                              if k in usage}
            choice = payload["choices"][0]
            event["finish_reason"] = choice.get("finish_reason")
            return choice["message"]["content"] or ""
        except Exception as exc:
            event["error_type"] = type(exc).__name__
            if isinstance(exc, urllib.error.HTTPError):
                event["http_status"] = exc.code
            raise
        finally:
            if ledger is not None:
                event["elapsed_s"] = round(time.time() - started, 3)
                ledger.record(event)
