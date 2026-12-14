#!/usr/bin/env python3
"""Deadlink Doctor - an AI agent that audits a URL list for link rot.

Instrumented with Sentry Agent Tracing: one gen_ai.invoke_agent span per run,
one gen_ai.chat span per model call (auto-instrumented for HF/Groq, manual for
Ollama) and one gen_ai.execute_tool span per tool call, failures marked as
errors.

Two behaviour versions so the same URL set can be run "naive" (v0) and
"fixed" (v1) and the traces compared:

    python agent.py --version v0 --runs 5
    python agent.py --version v1 --runs 5

Code written 2026-12-11 during the DEV x Sentry Agent Tracing Challenge entry
period, by AI agents, under the owner's direction. See README.md.
"""

import argparse
import json
import os
import sys
import time

import httpx

import llm
import telemetry
import tools

VERSIONS = {
    # v0 is naive on purpose: it is the "before" the traces are about.
    "v0": {
        "max_turns": 8,
        "max_tokens": 800,
        "timeout_s": 30.0,
        "include_text": True,      # raw HTML goes back to the model
        "max_body_chars": 20000,
        "retry_any_error": True,   # retries the identical call, unchanged
        "cache": False,
    },
    "v1": {
        "max_turns": 6,
        "max_tokens": 200,
        "timeout_s": 5.0,          # /delay/10 and the blackhole fail fast
        "include_text": False,     # ~200 bytes of structured result instead
        "max_body_chars": 0,
        "retry_any_error": False,  # retry only transient failures (not timeouts), once
        "cache": True,
    },
}

SYSTEM = (
    "You are Deadlink Doctor, a careful link-rot auditor.\n"
    "You are given a list of URLs. Check every URL with the fetch tool, then report.\n"
    "Reply with exactly one JSON object and nothing else: no prose, no code fences.\n"
    "Actions:\n"
    '  {"thought": "<short>", "action": "fetch", "urls": ["<url>", "<url>"]}\n'
    "     1 to 3 URLs per call, copied exactly from the list.\n"
    '  {"thought": "<short>", "action": "report", "summary": "<one sentence>"}\n'
    "     only after every URL has been fetched (successfully or not).\n"
    "A failed fetch still counts as checked: say what happened in your thought "
    "and continue with the other URLs. Never invent a URL that is not in the list."
)

FETCH_DESC = (
    "Fetch one URL and return {status, elapsed_ms, title, bytes}. "
    "Raises on 4xx/5xx, timeouts and connection errors."
)
REPORT_DESC = "Write the audit rows to a local JSON report file."

TOOL_DEFS = [
    {
        "name": "fetch_url",
        "description": FETCH_DESC,
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    },
    {
        "name": "write_report",
        "description": REPORT_DESC,
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "rows": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["rows"],
        },
    },
]


# ---------------------------------------------------------------- helpers


def genai_messages(messages):
    """OpenAI-style messages -> the {role, parts:[{type:text}]} shape Sentry uses."""
    out = []
    for message in messages:
        out.append(
            {
                "role": message.get("role", "user"),
                "parts": [{"type": "text", "content": str(message.get("content", ""))}],
            }
        )
    return out


def parse_action(text, allowed):
    """Return (action, error). Accepts stray prose/fences around the JSON object.

    Only URLs from the input list are accepted: a small model does not get to
    point this agent at arbitrary hosts.
    """
    if not text or not text.strip():
        return None, "empty reply"
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None, "no JSON object found"
    try:
        obj = json.loads(text[start : end + 1])
    except ValueError as exc:
        return None, "invalid JSON (%s)" % exc
    if not isinstance(obj, dict):
        return None, "JSON was not an object"
    action = str(obj.get("action", "")).strip().lower()
    if action == "fetch":
        urls = obj.get("urls")
        if isinstance(urls, str):
            urls = [urls]
        if not urls and obj.get("url"):
            urls = [obj["url"]]
        urls = [u.strip() for u in (urls or []) if isinstance(u, str) and u.strip()]
        if not urls:
            return None, "fetch action without urls"
        unknown = [u for u in urls if u not in allowed]
        if unknown:
            return None, "these URLs are not in the list: %s" % ", ".join(unknown[:3])
        return {"action": "fetch", "urls": urls[:3]}, None
    if action == "report":
        return {"action": "report", "summary": str(obj.get("summary", ""))[:500]}, None
    return None, "action must be 'fetch' or 'report'"


def task_message(urls, ledger):
    lines = []
    for i, url in enumerate(urls, 1):
        state = "checked" if ledger.get(url, {}).get("done") else "NOT checked"
        lines.append("%d. %s  [%s]" % (i, url, state))
    remaining = [line for line in lines if "NOT checked" in line]
    if not remaining:
        return "Every URL is checked now - reply with the report action."
    return (
        "URLs to audit:\n"
        + "\n".join(lines)
        + "\n\nFetch up to 3 URLs that are NOT checked yet, using the exact strings."
    )


def describe(record):
    if record.get("ok"):
        line = "%s -> %s OK in %s ms, %s bytes, title %r" % (
            record["url"],
            record.get("status"),
            record.get("elapsed_ms"),
            record.get("bytes"),
            record.get("title", ""),
        )
        if record.get("text"):
            line += "\nBody:\n" + record["text"]
        return line
    return "%s -> FAILED: %s" % (record["url"], record.get("error", "unknown error"))


def rows_from_ledger(urls, ledger):
    rows = []
    for url in urls:
        record = ledger.get(url) or {}
        if not record.get("done"):
            rows.append({"url": url, "checked": False, "ok": None})
        elif record.get("ok"):
            rows.append(
                {
                    "url": url,
                    "checked": True,
                    "ok": True,
                    "status": record.get("status"),
                    "elapsed_ms": record.get("elapsed_ms"),
                    "bytes": record.get("bytes"),
                    "title": record.get("title", ""),
                }
            )
        else:
            rows.append(
                {
                    "url": url,
                    "checked": True,
                    "ok": False,
                    "error": record.get("error", ""),
                }
            )
    return rows


# ---------------------------------------------------------------- tools


def do_fetch(url, cfg, ledger, counters):
    cached = ledger.get(url)
    if cfg["cache"] and cached and cached.get("done"):
        print("    %s cached from earlier in this run" % url)
        return cached

    call_args = {
        "url": url,
        "timeout_s": cfg["timeout_s"],
        "include_text": cfg["include_text"],
        "max_body_chars": cfg["max_body_chars"],
    }
    previous_error = None
    error_text = "no attempt made"
    attempts = 0
    while True:
        attempts += 1
        span_args = dict(call_args)
        if previous_error:
            # retry: same input, marked with the previous error in the trace
            span_args["previous_error"] = previous_error
        counters["tool_calls"] += 1
        try:
            with telemetry.tool_span("fetch_url", FETCH_DESC, span_args) as span:
                out = tools.fetch_url(**call_args)
                span.set("gen_ai.tool.call.result", out)
            record = {
                "url": url,
                "done": True,
                "ok": True,
                "status": out["status"],
                "elapsed_ms": out["elapsed_ms"],
                "bytes": out["bytes"],
                "title": out.get("title", ""),
            }
            if out.get("text"):
                record["text"] = out["text"]   # v0 only: the mistake on purpose
            return record
        except Exception as exc:
            counters["failed_tool_calls"] += 1
            error_text = "%s: %s" % (type(exc).__name__, str(exc)[:200])
            transient = (
                isinstance(exc, httpx.TransportError)
                and not isinstance(exc, httpx.TimeoutException)
            ) or (isinstance(exc, tools.HTTPStatus) and exc.status >= 500)
            if attempts >= 2:
                break
            if not (cfg["retry_any_error"] or transient):
                break
            previous_error = error_text
            print("    retry %s after %s" % (url, type(exc).__name__))
    return {"url": url, "done": True, "ok": False, "error": error_text}


def do_report(path, rows, counters):
    counters["tool_calls"] += 1
    try:
        with telemetry.tool_span(
            "write_report", REPORT_DESC, {"path": path, "rows": rows}
        ) as span:
            out = tools.write_report(path, rows)
            span.set("gen_ai.tool.call.result", out)
        print("  report written: %s (%d rows)" % (out["path"], out["rows"]))
        return out
    except Exception as exc:
        counters["failed_tool_calls"] += 1
        print("  report FAILED: %r" % exc)
        return None


# ------------------------------------------------------------------- run


def _count(counters, reply):
    counters["model_calls"] += 1
    counters["in_tokens"] += reply.input_tokens or 0
    counters["out_tokens"] += reply.output_tokens or 0


def run_once(cfg, urls, version, run_no, manual_chat):
    conversation_id = "run-%s-%d" % (version, run_no)
    telemetry.begin_run(conversation_id)
    ledger = {}
    counters = {
        "turns": 0,
        "model_calls": 0,
        "tool_calls": 0,
        "failed_tool_calls": 0,
        "in_tokens": 0,
        "out_tokens": 0,
        "model_error": None,
    }
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": task_message(urls, ledger)},
    ]
    started = time.time()
    trace_id = ""
    model_summary = ""

    with telemetry.agent_span(genai_messages(messages), TOOL_DEFS) as agent:
        trace_id = agent.trace_id
        print(
            "\n=== %s run %d | conversation %s | trace %s"
            % (version, run_no, conversation_id, trace_id or "(no DSN)")
        )
        for turn in range(1, cfg["max_turns"] + 1):
            counters["turns"] = turn
            try:
                reply = llm.complete(
                    messages, max_tokens=cfg["max_tokens"], manual_chat=manual_chat
                )
            except Exception as exc:
                # a provider refusal (413/429/context length) must not lose the run
                counters["model_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:200])
                agent.fail(exc)  # invoke_agent span goes error-status in Sentry
                print("  turn %d: model call FAILED: %s" % (turn, counters["model_error"]))
                break  # report + summary are still written below
            _count(counters, reply)
            action, error = parse_action(reply.text, urls)
            messages.append({"role": "assistant", "content": reply.text})
            if error:
                print("  turn %d: not an action (%s)" % (turn, error))
                messages.append(
                    {
                        "role": "user",
                        "content": "That reply was not a valid action: %s. "
                        "Reply with exactly one JSON object, nothing else." % error,
                    }
                )
                # one retry, visible as a second chat span
                try:
                    reply = llm.complete(
                        messages, max_tokens=cfg["max_tokens"], manual_chat=manual_chat
                    )
                except Exception as exc:
                    counters["model_error"] = "%s: %s" % (
                        type(exc).__name__,
                        str(exc)[:200],
                    )
                    agent.fail(exc)
                    print(
                        "  turn %d: model call FAILED: %s"
                        % (turn, counters["model_error"])
                    )
                    break
                _count(counters, reply)
                action, error = parse_action(reply.text, urls)
                messages.append({"role": "assistant", "content": reply.text})
                if error:
                    print("  turn %d: second parse failure, stopping this run" % turn)
                    break
            if action["action"] == "report":
                model_summary = action.get("summary", "")
                print("  turn %d: model asked to report: %s" % (turn, model_summary))
                break
            observed = []
            for url in action["urls"]:
                record = do_fetch(url, cfg, ledger, counters)
                ledger[url] = record
                line = describe(record)
                observed.append(line)
                print("  turn %d: %s" % (turn, line))
            messages.append(
                {
                    "role": "user",
                    "content": "Results:\n"
                    + "\n".join(observed)
                    + "\n\n"
                    + task_message(urls, ledger),
                }
            )

        # always leave a report behind, also when the turn cap fired
        rows = rows_from_ledger(urls, ledger)
        report = do_report("report-%s-run%d.json" % (version, run_no), rows, counters)
        agent.set(
            "gen_ai.output.messages",
            [
                {
                    "role": "assistant",
                    "parts": [
                        {
                            "type": "text",
                            "content": model_summary
                            or "(turn cap reached; report written from the ledger)",
                        }
                    ],
                }
            ],
        )

    wall_clock = round(time.time() - started, 1)
    dead = [r["url"] for r in rows if r.get("checked") and r.get("ok") is False]
    unchecked = [r["url"] for r in rows if not r.get("checked")]
    summary = {
        "version": version,
        "run": run_no,
        "conversation_id": conversation_id,
        "trace_id": trace_id,
        "model": llm.MODEL,
        "wall_clock_s": wall_clock,
        "turns": counters["turns"],
        "model_calls": counters["model_calls"],
        "tool_calls": counters["tool_calls"],
        "failed_tool_calls": counters["failed_tool_calls"],
        "input_tokens": counters["in_tokens"],
        "output_tokens": counters["out_tokens"],
        "model_error": counters.get("model_error"),
        "dead": dead,
        "unchecked": unchecked,
        "report": (report or {}).get("path"),
        "model_summary": model_summary,
    }
    line = json.dumps(
        {
            key: summary[key]
            for key in (
                "trace_id",
                "turns",
                "model_calls",
                "tool_calls",
                "failed_tool_calls",
                "input_tokens",
                "output_tokens",
                "wall_clock_s",
            )
        }
    )
    print("=== %s run %d done: %s" % (version, run_no, line))
    log_summary(summary)
    telemetry.flush()
    return summary


def log_summary(summary):
    os.makedirs("runs", exist_ok=True)
    with open(os.path.join("runs", "summary.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary, default=str) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Deadlink Doctor")
    parser.add_argument("--version", choices=["v0", "v1"], default="v1")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--urls", default="urls.txt")
    parser.add_argument(
        "--manual-chat-spans",
        choices=["on", "off", "auto"],
        default="auto",
        help="on = write gen_ai.chat spans ourselves; auto = only for ollama",
    )
    args = parser.parse_args(argv)

    cfg = VERSIONS[args.version]
    with open(args.urls, encoding="utf-8") as fh:
        urls = [
            line.strip()
            for line in fh
            if line.strip() and not line.strip().startswith("#")
        ]
    if not urls:
        sys.exit("no URLs in %s" % args.urls)
    manual_chat = args.manual_chat_spans == "on" or (
        args.manual_chat_spans == "auto" and llm.PROVIDER == "ollama"
    )

    if not telemetry.init(environment=args.version):
        print("WARNING: SENTRY_DSN not set (or sentry-sdk missing) - no spans will be sent.")
    print(
        "provider=%s model=%s version=%s urls=%d runs=%d manual_chat_spans=%s"
        % (llm.PROVIDER, llm.MODEL, args.version, len(urls), args.runs, manual_chat)
    )

    summaries = []
    for run_no in range(1, args.runs + 1):
        summaries.append(run_once(cfg, urls, args.version, run_no, manual_chat))
    print("\n%d run(s) complete; per-run summaries appended to runs/summary.jsonl" % len(summaries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
