"""Ask a model one question over HTTP. Every host here speaks the same chat format."""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from typing import Any

from switchcheck import judge
from switchcheck.plan import Look, Model, Plan
from switchcheck.problem import Problem
from switchcheck.store import Answer, Choice, Grade

TIMEOUT = 120.0
JUDGE_TOKENS = 2048  # Room for a judge that reasons first
# These hosts replaced `max_tokens` with a new name. The others still use the old one.
RENAMED_LIMIT = {"cerebras", "groq", "openai"}


class CallError(Exception):
    """A call that brought nothing to use. `status` is None if the host never replied, and 200 if it
    did but the judge's reply made no sense."""

    def __init__(self, message: str, status: int | None = None, wait: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.wait = wait  # How many seconds the host asks for


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """Following one could hand the API key to another host."""

    def redirect_request(self, *_: Any) -> None:
        return None


_opener = urllib.request.build_opener(_NoRedirects)


def api_key(model: Model) -> str | None:
    key = os.environ.get(model.key_name, "").strip()
    if not key and not model.local:
        raise Problem(f"set {model.key_name} in your environment to use {model.name}")
    return key or None


def ask(plan: Plan, side: str, prompt: str) -> Answer:
    messages = [{"role": "user", "content": prompt}]
    reply = _chat(plan.models[side], messages, plan.max_tokens, plan.temperature)
    return Answer(key=plan.key(side, prompt), model=plan.models[side].name, **reply)


def grade(plan: Plan, look: Look) -> Grade | Choice:
    """Ask the judge whether an answer agrees with the reference, or which of two is better."""
    question = look.question
    messages = judge.messages(question.prompt, question.reference, look.first, look.second)
    reply = _chat(plan.models["judge"], messages, JUDGE_TOKENS, plan.judge_temperature)
    said = reply.pop("text")
    try:
        if look.second is None:
            passed, reason = judge.parse(said)
        else:
            better, reason = judge.parse_choice(said)
    except ValueError as error:
        raise CallError(f"unreadable reply: {said[-200:]!r}", 200) from error
    same = {"key": plan.look_key(look), "judge": plan.models["judge"].name, "reason": reason}
    if look.second is None:
        return Grade(passed=passed, **same, **reply)
    return Choice(better=better, **same, **reply)


def _chat(
    model: Model, messages: list[dict[str, str]], max_tokens: int, temperature: float | None
) -> dict[str, Any]:
    """Send one chat request and return the parts of the reply worth keeping."""
    limit = "max_completion_tokens" if model.host in RENAMED_LIMIT else "max_tokens"
    body: dict[str, Any] = {
        "model": model.id,
        "messages": messages,
        limit: max_tokens,
    }
    if temperature is not None:
        body["temperature"] = temperature
    # Some hosts turn away Python's default user agent.
    headers = {"Content-Type": "application/json", "User-Agent": "switchcheck"}
    if key := api_key(model):
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(
        f"{model.url}/chat/completions", json.dumps(body).encode(), headers
    )
    asked_at = datetime.now(UTC).isoformat(timespec="seconds")
    started = time.monotonic()
    reply = _send(request)
    seconds = round(time.monotonic() - started, 3)
    try:
        choice = reply["choices"][0]
        text = choice["message"].get("content") or ""
        usage = reply.get("usage") or {}
        sent = sum(estimate_tokens(message["content"]) for message in messages)
        return {
            "text": text,
            "finish": choice.get("finish_reason"),
            "prompt_tokens": int(usage.get("prompt_tokens") or sent),
            "completion_tokens": int(usage.get("completion_tokens") or estimate_tokens(text)),
            "seconds": seconds,
            "model_id": reply.get("model"),
            "fingerprint": reply.get("system_fingerprint"),
            "asked_at": asked_at,
        }
    except (KeyError, IndexError, TypeError, AttributeError, ValueError) as error:
        raise CallError(f"unexpected reply: {json.dumps(reply)[:200]}", 502) from error


def _send(request: urllib.request.Request) -> Any:
    try:
        with _opener.open(request, timeout=TIMEOUT) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        with error:
            detail = _detail(error)
        raise CallError(detail, error.code, _seconds(error.headers.get("Retry-After"))) from error
    except TimeoutError as error:
        raise CallError(f"no answer in {TIMEOUT:.0f} seconds", 504) from error
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise CallError("timed out while connecting") from error
        raise CallError(f"cannot reach the host: {error.reason}") from error
    except (OSError, http.client.HTTPException) as error:
        raise CallError(f"the connection broke: {error}") from error
    except ValueError as error:
        raise CallError("the reply is not JSON", 502) from error


def _detail(error: urllib.error.HTTPError) -> str:
    try:
        text = error.read().decode("utf-8", "replace")
    except (OSError, http.client.HTTPException):
        text = ""
    try:
        text = str(json.loads(text)["error"]["message"])
    except (ValueError, KeyError, TypeError):
        pass
    return f"HTTP {error.code}: {' '.join(text.split())[:300] or error.reason}"


def _seconds(header: str | None) -> float | None:
    try:
        return max(0.0, float(header or ""))
    except ValueError:
        return None


def estimate_tokens(text: str) -> int:
    """About 4 characters each, for hosts that do not say and for costs before the first call."""
    return max(1, round(len(text) / 4))
