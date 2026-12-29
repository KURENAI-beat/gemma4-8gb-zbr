# Copyright 2026 harness2-local contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Unofficial local-LLM extension of google-research/harness2 (Apache-2.0).

"""Pure-stdlib OpenAI-compatible HTTP client for llama-server, Ollama, and LM Studio."""

from __future__ import annotations

import contextlib
import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

_ENDPOINT_LOCKS_GUARD = threading.Lock()
_ENDPOINT_LOCKS: dict[str, threading.Lock] = {}


def _get_endpoint_lock(api_base: str) -> threading.Lock:
    with _ENDPOINT_LOCKS_GUARD:
        lock = _ENDPOINT_LOCKS.get(api_base)
        if lock is None:
            lock = threading.Lock()
            _ENDPOINT_LOCKS[api_base] = lock
        return lock


def normalize_base_url(url: str) -> str:
    """Normalize a server base URL so endpoints resolve to `<root>/v1/...`."""
    cleaned = str(url or "").strip().rstrip("/")
    if not cleaned:
        raise ValueError("base_url must not be empty (e.g. http://127.0.0.1:8080/v1)")
    if cleaned.endswith("/v1"):
        return cleaned
    return cleaned + "/v1"


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    """Connection & sampling settings for one OpenAI-compatible endpoint."""

    base_url: str
    model: str
    api_key: str = "local"
    temperature: float = 0.2
    max_tokens: int = 2048
    timeout: int = 300
    max_retries: int = 2
    serial_queue: bool = True
    extra_body: dict[str, Any] = field(default_factory=dict)

    @property
    def api_base(self) -> str:
        return normalize_base_url(self.base_url)


@dataclass
class ChatResponse:
    """Normalized response from `/v1/chat/completions`."""

    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    prompt_ms: float = 0.0
    predicted_ms: float = 0.0
    wall_s: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


class OpenAICompatibleClient:
    """Minimal dependency-free client for `/v1/models` and `/v1/chat/completions`."""

    def __init__(self, cfg: OpenAICompatibleConfig):
        self.cfg = cfg
        self._lock = _get_endpoint_lock(cfg.api_base)
        self._stats_lock = threading.Lock()
        self._requests = 0
        self._prompt_tokens = 0
        self._cached_tokens = 0
        self._completion_tokens = 0
        self._total_wall_s = 0.0

    def stats(self) -> dict[str, Any]:
        """Return cumulative request & KV prefix-cache hit telemetry."""
        with self._stats_lock:
            denom = self._prompt_tokens + self._cached_tokens if self._prompt_tokens == 0 and self._cached_tokens > 0 else max(self._prompt_tokens, self._cached_tokens)
            hit_rate = round(self._cached_tokens / denom, 4) if denom > 0 else 0.0
            return {
                "requests": self._requests,
                "prompt_tokens": self._prompt_tokens,
                "cached_tokens": self._cached_tokens,
                "completion_tokens": self._completion_tokens,
                "cache_hit_rate": hit_rate,
                "total_wall_s": round(self._total_wall_s, 3),
                "serial_queue": self.cfg.serial_queue,
            }

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        return headers

    def health_check(self) -> dict[str, Any]:
        """Verify reachability via GET `/v1/models` without gcloud or Vertex AI."""
        url = f"{self.cfg.api_base}/models"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=min(15, self.cfg.timeout)) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            raise RuntimeError(
                f"Cannot reach local OpenAI-compatible endpoint at {url}: {type(exc).__name__}: {exc}\n"
                "Hint: start llama-server (`llama-server -m model.gguf -c 16384 --port 8080`) "
                "or Ollama (`ollama serve`, url=http://127.0.0.1:11434/v1)."
            ) from exc
        models = [m.get("id", "") for m in (data.get("data") or []) if isinstance(m, dict)]
        return {"ok": True, "url": url, "models": models}

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        """POST `/v1/chat/completions` with simple exponential backoff retry."""
        url = f"{self.cfg.api_base}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": self.cfg.max_tokens if max_tokens is None else max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if self.cfg.extra_body:
            payload.update(self.cfg.extra_body)

        body = json.dumps(payload).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            t0 = time.monotonic()
            req = urllib.request.Request(url, data=body, headers=self._headers(), method="POST")
            ctx_mgr = self._lock if self.cfg.serial_queue else contextlib.nullcontext()
            try:
                with ctx_mgr:
                    with urllib.request.urlopen(req, timeout=self.cfg.timeout) as resp:
                        raw = json.loads(resp.read().decode("utf-8", errors="replace"))
                wall_s = time.monotonic() - t0
                choices = raw.get("choices") or []
                if not choices:
                    raise RuntimeError(f"Empty choices in completion response: {str(raw)[:300]}")
                msg = choices[0].get("message") or {}
                content = msg.get("content") or ""
                if isinstance(content, list):
                    content = "".join(
                        p.get("text", "") for p in content if isinstance(p, dict)
                    )
                tcs = list(msg.get("tool_calls") or [])
                usage = raw.get("usage") or {}
                timings = raw.get("timings") or {}
                p_details = usage.get("prompt_tokens_details") or {}

                cache_n = int(timings.get("cache_n") or p_details.get("cached_tokens") or 0)
                prompt_tok = int(usage.get("prompt_tokens") or (int(timings.get("prompt_n") or 0) + cache_n))
                comp_tok = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
                prompt_ms = float(timings.get("prompt_ms") or 0.0)
                predicted_ms = float(timings.get("predicted_ms") or 0.0)

                with self._stats_lock:
                    self._requests += 1
                    self._prompt_tokens += prompt_tok
                    self._cached_tokens += cache_n
                    self._completion_tokens += comp_tok
                    self._total_wall_s += wall_s

                return ChatResponse(
                    content=str(content),
                    tool_calls=tcs,
                    prompt_tokens=prompt_tok,
                    cached_tokens=cache_n,
                    completion_tokens=comp_tok,
                    prompt_ms=round(prompt_ms, 2),
                    predicted_ms=round(predicted_ms, 2),
                    wall_s=round(wall_s, 3),
                    raw=raw,
                )
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
                last_err = RuntimeError(f"HTTP {exc.code} from {url}: {err_body}")
                if exc.code in (400, 401, 403, 404):
                    break
            except Exception as exc:
                last_err = exc
            if attempt < self.cfg.max_retries:
                time.sleep(1.5 * (2**attempt))

        raise RuntimeError(
            f"Chat completion failed against {url} (model={self.cfg.model}): {last_err}"
        ) from last_err
