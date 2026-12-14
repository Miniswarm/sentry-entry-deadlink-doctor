"""Model client - one function, four providers.

Provider chosen by env var, so the agent code never changes:
  LLM_PROVIDER=openrouter  OpenRouter free tier (OpenAI-compatible endpoint)  [default]
  LLM_PROVIDER=hf      Hugging Face Inference Providers (free tier, open-weight model)
  LLM_PROVIDER=groq    Groq free tier (OpenAI-compatible endpoint)
  LLM_PROVIDER=ollama  local Ollama (no signup; needs manual chat spans)

The default provider is openrouter, the one pinned for this challenge, so a
missing LLM_PROVIDER cannot silently fall through to the Hugging Face path
(which would need an HF_TOKEN we are deliberately not asking the owner for).

OpenRouter free models: 20 requests/min and 50 requests/UTC day unless the
account has ever bought >= $10 of credits, and failed (429) attempts count
toward the 50. Run one version's batch per UTC day and check
GET https://openrouter.ai/api/v1/key before each batch.

Reasoning models: nvidia/nemotron-3.5-lightning:free has thinking ON by
default. Reasoning tokens count against max_tokens, so with max_tokens=400 a
call can spend the whole budget thinking and return content="" (the parser
then sees nothing and the run looks broken, while the hidden reasoning still
inflates the gen_ai output-token counts). The OpenRouter path therefore sends
extra_body={"reasoning": {"enabled": False}}. If OpenRouter rejects that, use
{"effort": "none"}; if that fails too, use {"exclude": True} and raise
max_tokens to about 1500. Smoke check: one call must return non-empty content
with completion_tokens well under max_tokens.

Auto-instrumentation note: Sentry's OpenAI integration creates the gen_ai.chat
spans and token counts for the openrouter and groq paths (same openai client),
and the Hugging Face integration does it for hf. Do not hand-write chat spans
there too - it double-counts. Ollama has no integration, so llm.complete()
writes the span by itself. Force that path with --manual-chat-spans=on.
"""

import os

import httpx

import telemetry

DEFAULT_MODELS = {
    "openrouter": "nvidia/nemotron-3.5-lightning:free",
    "hf": "Qwen/Qwen2.5-7B-Instruct",
    "groq": "llama-3.1-8b-instant",
    "ollama": "qwen2.5:3b-instruct",
}
PROVIDER = os.environ.get("LLM_PROVIDER", "openrouter").strip().lower()
MODEL = os.environ.get("LLM_MODEL", "").strip() or DEFAULT_MODELS.get(PROVIDER, "")


class Reply(object):
    def __init__(self, text, input_tokens=None, output_tokens=None, model=""):
        self.text = text or ""
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.model = model or MODEL

    def __repr__(self):
        return "Reply(%r, in=%s, out=%s)" % (
            self.text[:60],
            self.input_tokens,
            self.output_tokens,
        )


def complete(messages, max_tokens=400, temperature=0.0, manual_chat=None):
    """One model call. Returns Reply(text, input_tokens, output_tokens, model)."""
    if manual_chat is None:
        manual_chat = PROVIDER == "ollama"
    if manual_chat:
        with telemetry.chat_span(MODEL, PROVIDER, messages) as span:
            text, in_tok, out_tok = _call(messages, max_tokens, temperature)
            span.set("gen_ai.response.model", MODEL)
            span.set(
                "gen_ai.output.messages",
                [{"role": "assistant", "parts": [{"type": "text", "content": text}]}],
            )
            span.set("gen_ai.response.finish_reasons", ["stop"])
            span.set("gen_ai.usage.input_tokens", in_tok)
            span.set("gen_ai.usage.output_tokens", out_tok)
        return Reply(text, in_tok, out_tok)
    text, in_tok, out_tok = _call(messages, max_tokens, temperature)
    return Reply(text, in_tok, out_tok)


def _call(messages, max_tokens, temperature):
    if PROVIDER == "openrouter":
        return _openrouter(messages, max_tokens, temperature)
    if PROVIDER == "hf":
        return _hf(messages, max_tokens, temperature)
    if PROVIDER == "groq":
        return _groq(messages, max_tokens, temperature)
    if PROVIDER == "ollama":
        return _ollama(messages, max_tokens, temperature)
    raise RuntimeError("unknown LLM_PROVIDER %r" % PROVIDER)


def _hf(messages, max_tokens, temperature):
    from huggingface_hub import InferenceClient

    client = InferenceClient(
        model=MODEL,
        token=os.environ.get("HF_TOKEN") or None,
        timeout=120,
    )
    out = client.chat_completion(
        messages=messages,
        max_tokens=int(max_tokens),
        temperature=float(temperature),
    )
    text = out.choices[0].message.content or ""
    usage = getattr(out, "usage", None)
    in_tok = getattr(usage, "prompt_tokens", None) if usage is not None else None
    out_tok = getattr(usage, "completion_tokens", None) if usage is not None else None
    return text, in_tok, out_tok


def _openrouter(messages, max_tokens, temperature):
    base_url = (
        os.environ.get("OPENAI_COMPAT_BASE_URL", "").strip()
        or "https://openrouter.ai/api/v1"
    )
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key and "openrouter.ai" in base_url:
        # Fail loudly at the first call rather than sending an empty bearer
        # token and mistaking the 401 for a model error. The base_url guard
        # keeps the Overseer's private smoke copy (a local/mock endpoint set
        # through OPENAI_COMPAT_BASE_URL) working without a real key.
        raise RuntimeError(
            "LLM_PROVIDER=openrouter but OPENROUTER_API_KEY is empty; "
            "refusing to run with no key"
        )
    return _openai_compat(messages, max_tokens, temperature, base_url, api_key)


def _groq(messages, max_tokens, temperature):
    return _openai_compat(
        messages,
        max_tokens,
        temperature,
        "https://api.groq.com/openai/v1",
        os.environ.get("GROQ_API_KEY", ""),
    )


def _openai_compat(messages, max_tokens, temperature, base_url, api_key):
    """One chat call to any OpenAI-compatible endpoint.

    max_retries=0: the openai SDK retries 429s twice by default, and on a free
    tier every retry burns another request without showing up in the trace.

    OpenRouter only: turn the model's hidden reasoning off (see module
    docstring). The model is OpenAI-compatible, so this rides in extra_body
    rather than a named SDK argument.
    """
    kwargs = {}
    if "openrouter.ai" in base_url:
        kwargs["extra_body"] = {"reasoning": {"enabled": False}}
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=120, max_retries=0)
    out = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=int(max_tokens),
        temperature=float(temperature),
        **kwargs
    )
    text = out.choices[0].message.content or ""
    usage = getattr(out, "usage", None)
    in_tok = getattr(usage, "prompt_tokens", None) if usage is not None else None
    out_tok = getattr(usage, "completion_tokens", None) if usage is not None else None
    return text, in_tok, out_tok


def _ollama(messages, max_tokens, temperature):
    resp = httpx.post(
        "http://127.0.0.1:11434/api/chat",
        json={
            "model": MODEL,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": float(temperature),
                "num_predict": int(max_tokens),
                # Ollama truncates long prompts at its default num_ctx
                # (2048-4096 depending on version), which would flatten v0's
                # token growth into nothing. Raise it so the traces show it.
                "num_ctx": 32768,
            },
        },
        timeout=300.0,
    )
    resp.raise_for_status()
    data = resp.json()
    text = (data.get("message") or {}).get("content") or ""
    return text, data.get("prompt_eval_count"), data.get("eval_count")
