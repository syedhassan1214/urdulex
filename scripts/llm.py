r"""
llm.py - one chat() function for many free LLM providers, with automatic fallback.

Put this file in:  urdulex\scripts\llm.py
Use it in draft_questions.py:

    from llm import chat, extract_json
    text = chat([{"role": "user", "content": prompt}])

How it works
- Every provider below speaks the same OpenAI-style "chat/completions" API.
- Only providers whose API key is set are used.
- On 429 (rate limit) or 5xx, that provider "rests" for a while and the next
  provider is tried at once. If every provider is resting, chat() waits for the
  first one to become free. Nothing is skipped.
- On 401/403 (bad key) or 404 (wrong model name), that provider is switched off
  for this run and a message is printed.

Setup (Windows cmd), set only the keys you have:
    set GROQ_API_KEY=...
    set GEMINI_API_KEY=...
    set MISTRAL_API_KEY=...
    set OPENROUTER_API_KEY=...
    set CEREBRAS_API_KEY=...
Optional:
    set LLM_PROVIDERS=groq,gemini,mistral,openrouter,cerebras   (order to try)
    set GROQ_MODEL=llama-3.1-8b-instant                          (override any model)

Model names change often. If a provider prints "model not found", open its
models page (links below) and set <NAME>_MODEL to a current model id.
"""

import json
import os
import random
import time
import urllib.error
import urllib.request

PROVIDERS = {
    # name: (endpoint, key env var, default model, models page)
    "groq": ("https://api.groq.com/openai/v1/chat/completions",
             "GROQ_API_KEY", "openai/gpt-oss-20b",
             "https://console.groq.com/docs/models"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
               "GEMINI_API_KEY", "gemini-3.5-flash-lite",
               "https://ai.google.dev/gemini-api/docs/models"),
    "mistral": ("https://api.mistral.ai/v1/chat/completions",
                "MISTRAL_API_KEY", "mistral-small-latest",
                "https://docs.mistral.ai/getting-started/models/"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions",
                   "OPENROUTER_API_KEY", "openrouter/free",
                   "https://openrouter.ai/models?max_price=0"),
    "cerebras": ("https://api.cerebras.ai/v1/chat/completions",
                 "CEREBRAS_API_KEY", "llama-3.3-70b",
                 "https://inference-docs.cerebras.ai/models/overview"),
}

TIMEOUT = 90            # seconds per request
BASE_REST = 20          # first rest after a 429, seconds
MAX_REST = 15 * 60      # longest rest (daily limits: provider sleeps 15 min, others carry on)

_rest_until = {}        # provider -> time when it may be used again
_strikes = {}           # provider -> consecutive 429s
_disabled = set()       # providers switched off for this run


def _active_providers():
    order = os.environ.get("LLM_PROVIDERS", ",".join(PROVIDERS)).split(",")
    names = []
    for name in (n.strip().lower() for n in order):
        if name in PROVIDERS and name not in _disabled and os.environ.get(PROVIDERS[name][1]):
            names.append(name)
    return names


def _model(name):
    return os.environ.get(f"{name.upper()}_MODEL", PROVIDERS[name][2])


def _post(name, messages, temperature, max_tokens):
    url, key_env, _, _ = PROVIDERS[name]
    model = _model(name)
    body = {"model": model, "messages": messages,
            "temperature": temperature, "max_tokens": max_tokens}
    # Gemini "thinks" by default and thinking can use up max_tokens before the answer.
    # 2.5 Flash can turn it off ("none"); newer models only lower it. GEMINI_REASONING overrides.
    if name == "gemini":
        effort = os.environ.get("GEMINI_REASONING")
        if effort is None and model.startswith("gemini-2.5") and "pro" not in model:
            effort = "none"
        if effort:
            body["reasoning_effort"] = effort
    # gpt-oss models on Groq are reasoning models: "low" keeps thinking short so the
    # JSON answer fits in max_tokens. Set GROQ_REASONING=medium/high, or empty to drop it.
    if name == "groq" and "gpt-oss" in model:
        effort = os.environ.get("GROQ_REASONING", "low")
        if effort:
            body["reasoning_effort"] = effort
    headers = {"Authorization": f"Bearer {os.environ[key_env]}",
               "Content-Type": "application/json",
               "Accept": "application/json",
               # Some APIs (Groq behind Cloudflare) block the default "Python-urllib" agent with 403.
               "User-Agent": "urdulex/0.1"}
    if name == "openrouter":
        headers["X-Title"] = "UrduLex"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        data = json.loads(r.read().decode("utf-8"))
    text = data["choices"][0]["message"].get("content") or ""
    if not text.strip():
        raise ValueError("empty answer")
    return text


def chat(messages, temperature=0.3, max_tokens=2048, verbose=True):
    """Send messages, return the answer text. Waits and switches provider on limits."""
    while True:
        names = _active_providers()
        if not names:
            raise RuntimeError("No usable provider: set at least one API key "
                               "(GROQ_API_KEY, GEMINI_API_KEY, MISTRAL_API_KEY, OPENROUTER_API_KEY, CEREBRAS_API_KEY).")

        now = time.time()
        ready = [n for n in names if _rest_until.get(n, 0) <= now]
        if not ready:
            wake = min(_rest_until[n] for n in names)
            wait = max(1, wake - now)
            if verbose:
                print(f"  sab providers ruke hue hain, {wait:.0f}s intezar...")
            time.sleep(wait)
            continue

        name = ready[0]
        try:
            text = _post(name, messages, temperature, max_tokens)
            _strikes[name] = 0
            return text
        except urllib.error.HTTPError as e:
            code = e.code
            if code == 429 or code >= 500:
                _strikes[name] = _strikes.get(name, 0) + 1
                ra = e.headers.get("retry-after") if e.headers else None
                try:
                    rest = float(ra)
                except (TypeError, ValueError):
                    rest = BASE_REST * (2 ** (_strikes[name] - 1))
                rest = min(MAX_REST, rest) + random.uniform(0, 2)
                _rest_until[name] = time.time() + rest
                if verbose:
                    print(f"  {name}: {code}, {rest:.0f}s aaram, agla provider try")
            else:
                # any other 4xx: switch this provider off for the run, show why, carry on
                detail = ""
                try:
                    detail = " ".join(e.read().decode("utf-8", "replace").split())[:300]
                except Exception:
                    pass
                _disabled.add(name)
                if code in (401, 403):
                    hint = "key galat/band, ya account verify nahi"
                elif code in (400, 404, 422):
                    hint = (f"model '{_model(name)}' ya settings sahi nahi; "
                            f"{PROVIDERS[name][3]} dekh kar {name.upper()}_MODEL set karein")
                else:
                    hint = "request qabool nahi hui"
                print(f"  {name}: {code} - {hint}. Is run mein band.\n     server: {detail}")
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
            _rest_until[name] = time.time() + BASE_REST
            if verbose:
                print(f"  {name}: {type(e).__name__} ({e}), agla provider try")


def extract_json(text):
    """Pull the first JSON array or object out of a model answer (no .index crash)."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    starts = [i for i in (text.find("["), text.find("{")) if i != -1]
    if not starts:
        raise ValueError("answer mein JSON nahi mila")
    start = min(starts)
    end = max(text.rfind("]"), text.rfind("}"))
    if end <= start:
        raise ValueError("JSON adhoora hai")
    return json.loads(text[start:end + 1])


if __name__ == "__main__":
    # quick test:  python scripts\llm.py
    print("Active providers:", _active_providers() or "koi nahi (keys set karein)")
    print(chat([{"role": "user", "content": "Reply with exactly: OK"}], max_tokens=10))