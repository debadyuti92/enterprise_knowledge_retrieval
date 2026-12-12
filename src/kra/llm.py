"""OpenRouter chat client with timeouts and retries.

Raises LLMError on failure so the agent can run its fallback chain.
"""

import os
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

URL = "https://openrouter.ai/api/v1/chat/completions"
REASONING_BUDGET = 1000  # hidden reasoning tokens per call


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    model: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost: float


def chat(model: str, messages: list[dict], temperature: float, max_tokens: int,
         timeout_s: float, retries: int = 1, simulate_timeout: bool = False) -> LLMResult:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise LLMError("OPENROUTER_API_KEY is not set")
    if simulate_timeout:
        raise LLMError("simulated timeout (SIMULATE_LLM_TIMEOUT)")
    # Claude 5.5 models spend output tokens on hidden reasoning, sometimes several hundred, and can
    # hit max_tokens with no visible text (finish_reason=length). Cap reasoning at REASONING_BUDGET
    # and add that budget on top of max_tokens so the visible answer keeps its full allowance.
    body = {"model": model, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens + REASONING_BUDGET, "reasoning": {"max_tokens": REASONING_BUDGET}}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
               "X-Title": "Enterprise Knowledge Retrieval"}
    last_err = None
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            r = httpx.post(URL, json=body, headers=headers, timeout=timeout_s)
            if r.status_code == 429 or r.status_code >= 500:
                raise LLMError(f"HTTP {r.status_code}")
            r.raise_for_status()
            data = r.json()
            usage = data.get("usage", {})
            text = data["choices"][0]["message"]["content"] or ""
            if not text.strip():
                raise LLMError(f"empty response (finish_reason={data['choices'][0].get('finish_reason')})")
            return LLMResult(
                text=text,
                model=data.get("model", model),
                latency_ms=(time.perf_counter() - t0) * 1000,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                cost=float(usage.get("cost", 0.0) or 0.0),
            )
        except (httpx.HTTPError, LLMError, KeyError, ValueError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(0.5 * (2 ** attempt))
    raise LLMError(f"{model} failed after {retries + 1} attempts: {last_err}")
