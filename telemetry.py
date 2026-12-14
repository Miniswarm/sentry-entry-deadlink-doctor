"""Every Sentry SDK call lives in this file.

Target: sentry-sdk 3.x only (see requirements.txt). Checked against the 3.1.0
source and MIGRATION_GUIDE.md:
  - start_span() takes name/attributes (no op=); the op is the "sentry.op" attribute
  - send_default_pii was removed; data_collection replaces it
  - init() returns None
  - sibling root spans share a trace unless new_trace() is called

Spans are no-ops when SENTRY_DSN is unset, so the agent can be smoke-run
without a DSN.
"""

import contextlib
import json
import os

try:
    import sentry_sdk
except ImportError:  # running without Sentry installed
    sentry_sdk = None

AGENT_NAME = "Deadlink Doctor"
_enabled = False


def _clean(value):
    """Keep attributes to str/int/float/bool; JSON-encode containers."""
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, default=str)[:8000]
    return str(value)[:8000]


def init(environment="dev", release="deadlink-doctor@0.1"):
    """Start the SDK. Returns True when traces are actually being sent."""
    global _enabled
    dsn = os.environ.get("SENTRY_DSN", "").strip()
    if sentry_sdk is None or not dsn:
        return False
    sentry_sdk.init(
        dsn=dsn,
        environment=environment,
        release=release,
        traces_sample_rate=1.0,
        data_collection={
            "gen_ai": {"inputs": True, "outputs": True},
            # 3.x no longer scrubs local variables by default; we share traces
            # publicly, so filter token/key-like names out of stack frames.
            "stack_frame_variables": {"mode": "denylist"},
        },
    )
    sentry_sdk.set_user({"id": "demo"})
    sentry_sdk.set_tag("agent.name", AGENT_NAME)
    _enabled = True
    return True


def begin_run(conversation_id):
    """New trace and one conversation id per run."""
    if not _enabled:
        return
    from sentry_sdk.ai import set_conversation_id

    sentry_sdk.new_trace()
    set_conversation_id(conversation_id)


def flush(timeout=10):
    if _enabled:
        sentry_sdk.flush(timeout=timeout)


class Span(object):
    """Thin wrapper so callers never touch the SDK object directly."""

    def __init__(self, raw=None):
        self._raw = raw

    def set(self, key, value):
        if self._raw is None or value is None:
            return
        self._raw.set_attribute(str(key), _clean(value))

    def fail(self, exc):
        self.set("error.type", type(exc).__name__)
        self.set("sentry.status.message", repr(exc)[:500])
        if self._raw is not None:
            self._raw.status = "error"

    @property
    def trace_id(self):
        if self._raw is None:
            return ""
        return str(self._raw.trace_id)


@contextlib.contextmanager
def _span(op, name, attributes=None):
    if not _enabled:
        yield Span(None)
        return
    attrs = {str(k): _clean(v) for k, v in (attributes or {}).items()}
    attrs["sentry.op"] = op
    with sentry_sdk.start_span(name=name, attributes=attrs) as raw:
        yield Span(raw)


@contextlib.contextmanager
def agent_span(input_messages, tool_definitions):
    """gen_ai.invoke_agent: one per agent run, wraps the whole loop."""
    with _span(
        "gen_ai.invoke_agent",
        "invoke_agent %s" % AGENT_NAME,
        {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.input.messages": input_messages,
            "gen_ai.tool.definitions": tool_definitions,
        },
    ) as span:
        yield span


@contextlib.contextmanager
def tool_span(name, description, arguments):
    """gen_ai.execute_tool: one per tool call. Failures are marked, never swallowed."""
    with _span(
        "gen_ai.execute_tool",
        "execute_tool %s" % name,
        {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.tool.name": name,
            "gen_ai.tool.description": description,
            "gen_ai.tool.call.arguments": arguments,
        },
    ) as span:
        try:
            yield span
        except Exception as exc:
            span.fail(exc)
            raise


@contextlib.contextmanager
def chat_span(model, provider, input_messages):
    """Manual gen_ai.chat span.

    Only for providers Sentry cannot auto-instrument (local Ollama), or when
    --manual-chat-spans=on is passed. Do NOT combine it with an auto-instrumented
    client: that double-counts calls and tokens.
    """
    with _span(
        "gen_ai.chat",
        "chat %s" % model,
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": provider,
            "gen_ai.request.model": model,
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.input.messages": input_messages,
        },
    ) as span:
        yield span
