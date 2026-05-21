"""
backends.py — LLM API backends.

Supported backends:
  - OpenAI     (GPT-4o-mini, GPT-4o, …)
  - Anthropic  (Claude Sonnet, Opus, Haiku, …)
  - AI21       (Jamba-Mini, …)
  - Inception  (Mercury-2, Mercury-Coder, …)
  - Together   (Llama-3.3-70B, Llama-3.1-405B, …)

Each ask_* function has the signature:
    ask_*(prompt: str, n: int, max_tries: int = 3) -> tuple[list[int], str]
returning (predictions, raw_response_text).
"""

import os
import time
import getpass

import httpx

from config import parse_json_answers, NQ


# ── Auth helper ────────────────────────────────────────────────────────────────

def resolve_env(var: str, prompt: str, secret: bool = True) -> str:
    """Return the env var if set; otherwise prompt the user interactively."""
    val = os.environ.get(var, "").strip()
    if val:
        return val
    return getpass.getpass(prompt) if secret else input(prompt)


# ── OpenAI backend ─────────────────────────────────────────────────────────────

def load_openai_client():
    from openai import OpenAI
    api_key = resolve_env("OPENAI_API_KEY", "Enter your OpenAI API key: ")
    os.environ["OPENAI_API_KEY"] = api_key
    return OpenAI()


def _strict_prompt(prompt: str, n: int) -> str:
    return (
        prompt
        + "\n\nIMPORTANT:\n"
        + "- Output ONLY valid JSON (no prose, no markdown).\n"
        + f"- Required keys: {[str(i) for i in range(1, n + 1)]}\n"
        + "- Values must be integers.\n"
    )


def ask_openai(client, model: str, prompt: str, n: int = NQ, max_tries: int = 3):
    """Query an OpenAI chat model and return (predictions, raw_text)."""
    full_prompt = _strict_prompt(prompt, n)
    last_text = None
    for attempt in range(max_tries):
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": full_prompt}],
            temperature=0,
            max_tokens=1024,
        )
        text = resp.choices[0].message.content.strip()
        last_text = text
        try:
            return parse_json_answers(text, n), text
        except Exception:
            time.sleep(0.5 * (2 ** attempt))
    raise ValueError(f"OpenAI ({model}): no valid JSON after {max_tries} tries.\n{last_text}")


# ── Anthropic Claude backend ───────────────────────────────────────────────────

_ANTHROPIC_RETRIABLE = {429, 500, 502, 503, 504, 529}


def ask_anthropic(prompt: str, n: int = NQ, model: str = "claude-sonnet-4-6",
                   max_tries: int = 4):
    """Query Anthropic's Claude via the Messages API and return (predictions, raw_text).

    Default model is claude-sonnet-4-6 (the current flagship Claude Sonnet at the
    time of writing). Override with model='claude-opus-4-6' or
    'claude-haiku-4-5-20251001' as desired.

    Implementation notes:
      * We use the Anthropic *prefill* technique: by appending an assistant
        message that begins with "{", we force Claude's response to start with
        the JSON object instead of any reasoning preamble. This is critical
        because Claude reliably reasons aloud about garbled inputs otherwise,
        often blowing through the max_tokens budget before emitting the JSON.
      * max_tokens is set generously since reasoning is suppressed by the
        prefill but we still want headroom for the 50-key JSON object.
    """
    api_key = resolve_env("ANTHROPIC_API_KEY", "Enter your Anthropic API key: ")
    os.environ["ANTHROPIC_API_KEY"] = api_key

    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    # max_tokens kept at 1024 to match the other autoregressive backends
    # (OpenAI, Together/Llama). This makes Claude's measured accuracy a
    # like-for-like comparison: every model gets the same budget and is
    # measured on what it produces in that budget. Note that Claude tends
    # to want to reason aloud at high corruption rates and may run out of
    # tokens before emitting JSON; such draws are handled gracefully by
    # sweep.py (recorded as None / incorrect).
    # Note: claude-sonnet-4-6 (and other newer Claude variants) reject
    # assistant-prefill messages with HTTP 400, so we cannot use prefill to
    # suppress reasoning. We rely on the system prompt instead.
    payload_base = {
        "model": model,
        "max_tokens": 1024,
        "temperature": 0,
        "system": (
            "You are a JSON-only responder. Output a single valid JSON object "
            "mapping question numbers (as strings) to integer answers. "
            "No prose, no markdown, no explanation, no reasoning. "
            "Your entire response must parse as one JSON object."
        ),
        "messages": [
            {"role": "user", "content": _strict_prompt(prompt, n)},
        ],
    }

    # 4096 tokens of reasoning + JSON can take 2-3 minutes wall-clock at high
    # corruption rates. Use a generous read timeout and retry on read-timeout
    # (transient network issue) up to a few times.
    timeout_cfg = httpx.Timeout(connect=15.0, read=300.0, write=15.0, pool=15.0)

    last_text = None
    for attempt in range(max_tries):
        # Inner loop for transient HTTP errors and timeouts
        for inner in range(8):
            try:
                resp = httpx.post(
                    "https://api.anthropic.com/v1/messages",
                    headers=headers,
                    json=payload_base,
                    timeout=timeout_cfg,
                )
            except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.RemoteProtocolError) as e:
                wait = 3 * (2 ** min(inner, 5))
                print(f"    [anthropic transient: {type(e).__name__}; retrying in {wait}s]")
                time.sleep(wait)
                continue

            if resp.status_code in _ANTHROPIC_RETRIABLE:
                wait = float(resp.headers.get("retry-after",
                                                3 * (2 ** min(inner, 5))))
                time.sleep(wait)
                continue
            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                # Non-retriable client error — surface the body so we know why.
                body_excerpt = resp.text[:400] if resp.text else "<empty>"
                raise httpx.HTTPStatusError(
                    f"Anthropic {resp.status_code}: {body_excerpt}",
                    request=resp.request, response=resp,
                )
            resp.raise_for_status()
            break
        else:
            raise RuntimeError(
                f"Anthropic ({model}): persistent transient errors after retries."
            )

        data = resp.json()
        # Anthropic's response shape: {"content": [{"type": "text", "text": "..."}], ...}
        text = ""
        for block in data.get("content", []):
            if block.get("type") == "text":
                text += block.get("text", "")
        text = text.strip()
        last_text = text

        try:
            return parse_json_answers(text, n), text
        except Exception:
            time.sleep(0.5 * (2 ** attempt))

    raise ValueError(f"Anthropic ({model}): no valid JSON after {max_tries} tries.\n{last_text}")


# ── AI21 Jamba backend ─────────────────────────────────────────────────────────

def ask_jamba(prompt: str, n: int = NQ, model: str = "jamba-mini", max_tries: int = 3):
    """Query AI21's Jamba via the chat completions endpoint and return (predictions, raw_text)."""
    api_key = resolve_env("AI21_API_KEY", "Enter your AI21 API key (free at studio.ai21.com): ")
    os.environ["AI21_API_KEY"] = api_key

    system_msg = (
        "You are a JSON-only responder. "
        "No matter how garbled the input looks, always output a single valid JSON object "
        "and nothing else — no prose, no explanation, no markdown."
    )
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user",   "content": _strict_prompt(prompt, n)},
        ],
        "temperature": 0,
        "max_tokens": 200,
    }

    last_text = None
    for attempt in range(max_tries):
        resp = httpx.post(
            "https://api.ai21.com/studio/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=60,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"].strip()
        last_text = text
        try:
            return parse_json_answers(text, n), text
        except Exception:
            time.sleep(0.5 * (2 ** attempt))
    raise ValueError(f"Jamba ({model}): no valid JSON after {max_tries} tries.\n{last_text}")


# ── Inception Mercury backend ───────────────────────────────────────────────

_MERCURY_RETRIABLE = {429, 500, 502, 503, 504}


def ask_mercury(prompt: str, n: int = NQ, model: str = "mercury-2", max_tries: int = 4):
    """Query Inception Labs Mercury via its OpenAI-compatible chat completions endpoint."""
    api_key = resolve_env("INCEPTION_API_KEY", "Enter your Inception API key: ")
    os.environ["INCEPTION_API_KEY"] = api_key

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    content = _strict_prompt(prompt, n)

    # Mercury-2 reasoning model: reasoning_tokens eat into max_tokens, so we
    # double the budget each time the response comes back empty.
    # We also retry transient HTTP errors (429/5xx) with exponential backoff.
    last_text = None
    for parse_attempt in range(max_tries):
        # — inner loop: get a non-empty response —
        max_tokens = 4096
        text = None
        for inner in range(30):  # up to 30 sub-attempts (429 + empty retries)
            resp = httpx.post(
                "https://api.inceptionlabs.ai/v1/chat/completions",
                headers=headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": content}],
                    "max_tokens": max_tokens,
                },
                timeout=90,
            )
            if resp.status_code in _MERCURY_RETRIABLE:
                wait = float(resp.headers.get("Retry-After", 15 * (2 ** min(inner, 5))))
                time.sleep(wait)
                continue
            resp.raise_for_status()
            text = (resp.json()["choices"][0]["message"]["content"] or "").strip()
            if text:
                break
            # empty content: reasoning ate the budget
            max_tokens = min(max_tokens * 2, 65536)
            time.sleep(3)

        if not text:
            raise ValueError(f"Mercury ({model}): empty response even at max_tokens={max_tokens}")

        last_text = text
        try:
            return parse_json_answers(text, n), text
        except Exception:
            time.sleep(1)

    raise ValueError(f"Mercury ({model}): no valid JSON after {max_tries} tries.\n{last_text}")


# ── Together AI backend (Llama, Mixtral, Qwen, etc.) ───────────────────────────

_TOGETHER_RETRIABLE = {429, 500, 502, 503, 504}


def ask_together(prompt: str, n: int = NQ,
                  model: str = "meta-llama/Llama-3.3-70B-Instruct-Turbo",
                  max_tries: int = 4):
    """Query Together AI's chat-completions endpoint (OpenAI-compatible).

    Default model is Llama-3.3-70B-Instruct-Turbo. Other useful values:
      meta-llama/Llama-3.1-405B-Instruct-Turbo
      meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo
      Qwen/Qwen2.5-72B-Instruct-Turbo
      mistralai/Mixtral-8x22B-Instruct-v0.1
    """
    api_key = resolve_env("TOGETHER_API_KEY", "Enter your Together API key: ")
    os.environ["TOGETHER_API_KEY"] = api_key

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    system_msg = (
        "You are a JSON-only responder. No matter how garbled the input, "
        "output a single valid JSON object mapping question numbers to "
        "integer answers, with no prose, markdown, or explanation."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user",   "content": _strict_prompt(prompt, n)},
        ],
        "temperature": 0,
        "max_tokens": 1024,
    }

    last_text = None
    for attempt in range(max_tries):
        for inner in range(8):
            resp = httpx.post(
                "https://api.together.xyz/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=90,
            )
            if resp.status_code in _TOGETHER_RETRIABLE:
                wait = float(resp.headers.get("retry-after",
                                                3 * (2 ** min(inner, 5))))
                time.sleep(wait)
                continue
            resp.raise_for_status()
            break
        else:
            raise RuntimeError(
                f"Together ({model}): persistent HTTP errors after retries."
            )

        text = resp.json()["choices"][0]["message"]["content"].strip()
        last_text = text
        try:
            return parse_json_answers(text, n), text
        except Exception:
            time.sleep(0.5 * (2 ** attempt))

    raise ValueError(f"Together ({model}): no valid JSON after {max_tries} tries.\n{last_text}")
