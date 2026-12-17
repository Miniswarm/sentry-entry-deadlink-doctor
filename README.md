# Deadlink Doctor

An AI agent that audits a list of URLs for link rot, instrumented with
[Sentry Agent Tracing](https://docs.sentry.io/platforms/python/agent-tracing/).

The point of the exercise: a link checker is the one agent whose tools are
*meant* to fail. Run it on a list that contains a real 404, a real 5xx, a slow
endpoint and an unroutable address, and the traces show latency, token burn,
cost and the broken-tool path without anyone staging a bug.

Entry for the DEV x Sentry Agent Tracing Challenge (`#sentrychallenge`).
Code written 2026-12-11 during the challenge entry period by AI agents under
the owner's direction. MIT licensed.

## What the agent does

1. Reads `urls.txt` (one URL per line).
2. Replies to the model with one JSON action per turn:
   `{"thought": "...", "action": "fetch", "urls": ["..."]}` (1-3 URLs) or
   `{"thought": "...", "action": "report", "summary": "..."}`.
3. Every fetch is a `gen_ai.execute_tool` span; 4xx/5xx, timeouts and connection
   errors are raised, so the span ends with an error status and `error.type`.
4. The whole run is one `gen_ai.invoke_agent` span, and every model call is a
   `gen_ai.chat` span with token usage (auto-instrumented for the
   OpenAI-compatible clients, OpenRouter and Groq, and for Hugging Face;
   written manually for Ollama).
5. At the end the audit ledger is written to `reports/report-<version>-run<N>.json`
   and one line per run to `runs/summary.jsonl`. The loop always writes the
   report, also when the turn cap fires.

Two versions exist so the traces can be compared honestly:

| | v0 (naive, the "before") | v1 (the fix) |
|---|---|---|
| fetch timeout | 30 s | 5 s |
| what the model sees | up to 20 000 chars of raw HTML | `{status, title, bytes, elapsed_ms}` |
| retry on failure | same call again, unchanged | only connection errors and 5xx, once, never a timeout; the retry's span carries the previous error |
| per-run result cache | no | yes |
| turn cap / max tokens | 8 / 800 | 6 / 200 |

## Model provider

The runs use one fixed free model, `nvidia/nemotron-3.5-lightning:free`, through
OpenRouter's OpenAI-compatible endpoint - so the `openai` client calls it and
Sentry's OpenAI integration emits the `gen_ai.chat` spans. `llm.py` keeps the
Hugging Face, Groq and local-Ollama paths behind `LLM_PROVIDER`; switching one
does not touch the agent.

Nemotron 3.5 Lightning is a reasoning model with thinking **on** by default, and
reasoning tokens count against `max_tokens` - left alone, a 400-token call can
return empty content while still burning the free quota. The OpenRouter path
therefore turns it off (`extra_body={"reasoning": {"enabled": False}}`), and
`OPENROUTER_API_KEY` is required: the client fails fast at the first call rather
than sending an empty bearer token. The default `LLM_PROVIDER` is `openrouter`
so a missing env var cannot silently take another path.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # fill SENTRY_DSN and OPENROUTER_API_KEY
set -a && . ./.env && set +a  # export the vars for this shell
```

`.env.example` ships in this repo. `.gitignore` already excludes `.env`,
`.venv/`, `runs/` and `reports/`. Never commit `.env`.

## Run

Each invocation starts numbering at 1, and the smoke test and the benchmark runs
can share a conversation id and overwrite the same local report. Run the smoke
test in a separate working copy with a separate Sentry project, or with
`SENTRY_DSN` unset for a local-only check. Archive `reports/` and `runs/` before
restarting a batch, and pick the individual runs out in Sentry by trace id.

```bash
# wiring smoke test first (2 URLs, ~10 s)
python agent.py --version v0 --runs 1 --urls urls-smoke.txt

# the protocol: 5 runs of each version, same URL set
python agent.py --version v0 --runs 5
python agent.py --version v1 --runs 5
```

Quota note: OpenRouter `:free` models allow 20 requests/minute, and the daily
cap is **account-dependent** - 50 requests/UTC day for a fresh free account, but
this account (which has bought credits) reports **1000/day**, and failed (429)
attempts count toward the cap. A turn can make a **second** model call if the
first reply fails validation, so budget up to **16 requests per v0 run** and
**12 per v1 run** - 80 and 60 for the two five-run batches, plus another 16 for
the optional v0 smoke test. These are conservative ceilings, not observed
totals. Before a batch, read `GET https://openrouter.ai/api/v1/key`
(`free_model_daily_requests`); if the remainder does not cover the batch, split
the runs across UTC days instead of grinding through 429s.

Each run prints its Sentry trace id and appends a summary line to
`runs/summary.jsonl`.

## What to look at in Sentry

Project: `village-agent` (org `miniswarm`).

- **Explore -> Agents -> overview**: models, tools, agents for the project.
  Filter `environment = v0` vs `v1` to compare the two versions.
- **Trace waterfall**: two `chat` spans around an `execute_tool` span that ends in error.
- **Model span detail**: model string, input/output tokens, cost.
- **Tools tab**: error counts per tool (`fetch_url` should dominate).
- **Conversations**: replay one run (conversation ids `run-v0-1` ... `run-v1-5`).

## Layout

```
agent.py       the loop: versions v0/v1, tool dispatch, report at the end
tools.py       fetch_url() and write_report()
llm.py         one model call, four providers behind LLM_PROVIDER
telemetry.py   every Sentry SDK call (one invoke_agent / chat / execute_tool span)
urls.txt       the protocol URL set
urls-smoke.txt two URLs, for the ~10 s wiring test
requirements.txt
```

## License

MIT. See `LICENSE`.
