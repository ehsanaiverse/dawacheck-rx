"""The only place that calls Gemini (SPEC 7.1, 7.4): retries, fallback, timeout, at most 3 calls per request."""
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from app.config import get_settings

BACKOFF_S = (1, 2, 4)
MAX_CALLS = 3  # Gemini calls per request, all retries included
MIN_CALL_S = 5  # don't start a call with less time than this left in the total budget
_sleep = time.sleep  # replaced in tests


class GeminiError(Exception):
    def __init__(self, http_status: int, code: str, detail: str):
        super().__init__(detail)
        self.http_status = http_status
        self.code = code
        self.detail = detail


class _Busy(Exception):
    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


class _Timeout(Exception):
    pass


class _OutOfTime(Exception):
    pass


log = logging.getLogger("dawacheck.gemini")


@dataclass
class GeminiResult:
    data: BaseModel
    model_id: str
    latency_ms: int


def _call_once(client: genai.Client, model: str, parts: list, prompt: str, schema: type[BaseModel],
               timeout_s: float, kb: int, system: str | None = None, thinking_level: str = "low"):
    """One SDK call with a hard wall-clock limit. httpx's timeout is per read, not total, so the SDK call
    runs in a daemon thread and we stop waiting after timeout_s (HttpOptions.timeout is in milliseconds)."""
    box: dict = {}

    def run():
        try:
            box["resp"] = client.models.generate_content(
                model=model,
                contents=[*parts, prompt],
                config=types.GenerateContentConfig(
                    system_instruction=system or None,
                    response_mime_type="application/json",
                    response_schema=schema,
                    thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
                    http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
                ),
            )
        except BaseException as e:  # re-raised in the caller's thread
            box["err"] = e

    start = time.monotonic()
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout_s)
    took = time.monotonic() - start
    if t.is_alive():
        log.warning("gemini model=%s sent=%dKB latency=%.1fs status=timeout", model, kb, took)
        raise _Timeout()
    err = box.get("err")
    if err is None:
        log.info("gemini model=%s sent=%dKB latency=%.1fs status=ok", model, kb, took)
        return box["resp"]
    log.warning("gemini model=%s sent=%dKB latency=%.1fs status=error %s %s", model, kb, took,
                type(err).__name__, getattr(err, "code", ""))
    if isinstance(err, errors.APIError):
        if err.code in (429, 503):
            raise _Busy(err.code) from err
        if err.code == 504:
            raise _Timeout() from err  # server-side deadline
        if err.code in (401, 403) or (err.code == 400 and "API key" in str(err.message)):
            raise GeminiError(502, "gemini_setup",
                              "Gemini free tier is not available for this key. Use a key from another Google project.") from err
        raise GeminiError(502, "gemini_unreachable", f"Gemini returned an error ({err.code}).") from err
    if isinstance(err, httpx.TimeoutException):
        raise _Timeout() from err
    if isinstance(err, (httpx.TransportError, OSError)):
        raise GeminiError(502, "gemini_unreachable", "Can't reach Gemini. Check the internet connection.") from err
    raise err


def new_budget() -> "_Budget":
    """A budget for one whole request: MAX_CALLS Gemini calls and GEMINI_TOTAL_S seconds."""
    return _Budget(get_settings().GEMINI_TOTAL_S)


class _Budget:
    """Per-request limits: at most MAX_CALLS Gemini calls and GEMINI_TOTAL_S seconds in total."""
    def __init__(self, total_s: float):
        self.calls = MAX_CALLS
        self.deadline = time.monotonic() + total_s

    def remaining(self) -> float:
        return self.deadline - time.monotonic()


def _call_with_backoff(client, parts, prompt, schema, settings, budget: _Budget, kb: int, system: str | None = None,
                       thinking_level: str = "low"):
    """429/503 on the main model: wait 1 s and try it again, then try the fallback model once (if set).
    A timeout on the main model goes straight to the fallback. Calls come out of `budget` (max 3 per request)."""
    main, fallback = settings.GEMINI_MODEL, settings.GEMINI_FALLBACK_MODEL
    model, delays = main, iter(BACKOFF_S)
    busy_codes: dict[str, int] = {}  # last busy HTTP code per model
    timed_out = False
    while budget.calls > 0:
        left = budget.remaining()
        if left < MIN_CALL_S:
            timed_out = True
            break
        budget.calls -= 1
        try:
            return _call_once(client, model, parts, prompt, schema, min(settings.GEMINI_TIMEOUT_S, left), kb,
                              system, thinking_level), model
        except _Busy as e:
            busy_codes[model] = e.code
            if model != main:
                break  # the fallback is tried once
            can_fallback = bool(fallback) and budget.calls > 0
            delay = next(delays, None)
            if can_fallback and (budget.calls == 1 or delay is None):
                model = fallback  # keep the last call for the fallback
            elif delay is not None and budget.calls > 0 and budget.remaining() >= delay + MIN_CALL_S:
                _sleep(delay)
            else:
                break
        except _Timeout:
            timed_out = True
            if model == main and fallback:
                model = fallback
            else:
                break
    if busy_codes.get(main) == 429 and (not fallback or busy_codes.get(fallback) == 429):
        raise GeminiError(429, "quota_exhausted",
                          "Gemini free quota is used up. Wait, use another API key, or use saved demo photos.")
    if timed_out:
        raise GeminiError(504, "gemini_timeout", "Gemini took too long. Try again.")
    raise GeminiError(502, "gemini_busy", "Gemini is busy right now. Try again in a minute.")


def generate_json(
    parts: list,
    prompt: str,
    schema: type[BaseModel],
    check: Callable[[BaseModel], None] | None = None,
    system: str | None = None,
    budget: "_Budget | None" = None,
    thinking_level: str = "low",
) -> GeminiResult:
    """Call Gemini for JSON matching `schema`. `check` raises ValueError for extra rules (e.g. image_index range).
    `system`: the system instruction (prompts/system.txt for extraction): read and extract only, never advise.
    Invalid JSON is retried once with the error appended to the prompt.
    Everything (retries, backoff, fallback, JSON retry) stays within GEMINI_TOTAL_S seconds.
    `budget`: share one request's budget across several generate_json calls (the chat assistant: photo reading
    plus phrasing, still at most MAX_CALLS calls in all). Default: a fresh budget for this call.
    `thinking_level`: "low" for everything except the handwritten prescription reading, which asks for "medium"."""
    settings = get_settings()
    if not settings.GEMINI_API_KEY:
        raise GeminiError(502, "gemini_setup", "GEMINI_API_KEY is not set in backend/.env.")
    client = genai.Client(api_key=settings.GEMINI_API_KEY)
    budget = budget or _Budget(settings.GEMINI_TOTAL_S)
    kb = round(sum(len(p.inline_data.data) for p in parts if getattr(p, "inline_data", None)) / 1024)
    error = None
    for _ in range(2):
        full_prompt = prompt if error is None else (
            f"{prompt}\n\nYour previous answer was invalid: {error}\nReturn JSON that matches the schema exactly."
        )
        start = time.monotonic()
        resp, model_id = _call_with_backoff(client, parts, full_prompt, schema, settings, budget, kb, system,
                                                thinking_level)
        latency_ms = int((time.monotonic() - start) * 1000)
        try:
            data = schema.model_validate_json(resp.text or "")
            if check:
                check(data)
            return GeminiResult(data=data, model_id=model_id, latency_ms=latency_ms)
        except (ValidationError, ValueError) as e:
            error = str(e)[:1000]
            if budget.calls == 0:
                break
    raise GeminiError(502, "gemini_bad_json", "Gemini's answer could not be read. Try again.")
