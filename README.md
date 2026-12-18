# deepagents-sbx-playground

Runnable playgrounds for the **Docker Cloud Sandboxes** path of
[`deepagents-sbx`](https://github.com/restuhaqza/deepagents-sbx), in **Python** and
**TypeScript/Bun**. Both read the same `.env`, take the same flags, and talk to the same
agent — pick whichever runtime you prefer.

| Script | What it is |
|---|---|
| **`chat_playground.py`** | An interactive terminal chat with a Deep Agent whose tools (`execute`, `write_file`, `edit_file`, …) run **inside a Docker Cloud Sandbox microVM** — not on your machine. Full-screen TUI by default, inline REPL with `--plain`. |
| **`chat_tui.py`** | The Textual app behind the default TUI (transcript, tool cards, status bar). |
| **`cloud_playground.py`** | A non-interactive PASS/FAIL report that exercises the cloud backend end to end. |
| **`ts/`** | The TypeScript twin, run with **Bun** (`bun run start`). Ink TUI, its own `sbx`-backed sandbox backend. See [`ts/README.md`](ts/README.md). |

The chat playground is the quickest way to *watch* an agent plan, run code, and
edit files inside a disposable sandbox. It defaults to DeepSeek's official API
(`deepseek-flash` = **DeepSeek-V4.1-Flash**) and is configured entirely through
a `.env` file.

> Cloud sandboxes are **billable**. Every script defaults to the cheapest `micro`
> shape, a short TTL, and removal on exit, so Ctrl-C still tears everything down.

## Quick start (chat)

Requires Python 3.12–3.14. `uv` reads `.python-version` and selects 3.12 automatically.

```bash
# 1. Docker Sandboxes prerequisites (once)
sbx login
sbx --cloud policy init balanced      # optional; cloud egress is deny-all by default

# 2. Configure the model
cp .env.example .env                  # then set LLM_API_KEY

# 3. Validate config + auth without creating anything
uv run chat_playground.py --check

# 4. Chat (prompts before creating the billable sandbox)
uv run chat_playground.py
```

With pip instead of [uv](https://docs.astral.sh/uv/):

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r <(uv export --no-hashes)   # or: pip install deepagents deepagents-sbx langchain-deepseek langchain-openai python-dotenv textual
python chat_playground.py --plain
```

### Quick start (TypeScript / Bun)

Same `.env`, same flags — run with [Bun](https://bun.sh):

```bash
cd ts
bun install
cp ../.env .env           # load the repo's .env (or use --env-file ../.env)
bun run check             # validate config + `sbx` auth, creates nothing
bun run start             # full-screen Ink TUI
bun run start -- --plain  # inline REPL
```

See [`ts/README.md`](ts/README.md) for the design notes.

### A typical session (inline REPL, `--plain`)

```text
you › write a Python script that prints the first 10 primes, then run it

assistant › I'll create the script and run it.
  ⚙ write_file {"file_path": "/home/agent/workspace/primes.py", "content": "..."}
     ↳ Updated file /home/agent/workspace/primes.py [write_file]
  ⚙ execute {"command": "python3 /home/agent/workspace/primes.py"}
     ↳ 2 3 5 7 11 13 17 19 23 29

assistant › Done — created /home/agent/workspace/primes.py and it prints 2 3 5 7 11 13 17 19 23 29.
  ⏱  68.4 tok/s  ·  out 212 (reasoning 96) in 3.1s
  ⏣  context 1,530 / 1,000,000 tok (0.2%)
  Σ  session  ·  1 turn(s)  ·  in 2,940 / out 212 tok  ·  68.4 tok/s avg
```

Everything the agent does happens inside the sandbox. Use `/download` to pull a
file out for inspection.

### The TUI (default)

On an interactive terminal the playground opens a **full-screen Textual app**:

```
┌ Deep Agents × Docker Cloud Sandboxes ───────────────────────────────┐
│ you › write a script that prints the first 10 primes, then run it    │
│                                                                      │
│ ⚙ write_file                                              ▼          │
│   {"file_path": "/home/agent/workspace/primes.py", ...}              │
│   ↳ Updated file /home/agent/workspace/primes.py                     │
│                                                                      │
│ assistant ›                                                          │
│   ## Result                                                          │
│   Created primes.py and ran it:                                      │
│    • prints the first 10 primes                                      │
│                                                                      │
│ ⏱ 68.4 tok/s · out 212 in 3.1s                                       │
├──────────────────────────────────────────────────────────────────────┤
│ deepseek-flash · cloud:chat-… · ttl 30m · 68 tok/s · ctx 1,530 (0.15%)│
│ Ask the agent…                                                       │
└ ctrl+c quit    f1 help    ctrl+l redraw                             ┘
```

* streaming **Markdown** answers, and **collapsible tool cards** (click to
  expand args/results);
* a **status bar** with model, sandbox, TTL, live tok/s and context usage;
* `/help` (or `f1`) opens the command reference; `ctrl+l` redraws,
  `ctrl+t` shows the TTL, `ctrl+c` quits.

`--plain` switches to the inline REPL (also used automatically when output is
piped or Textual is unavailable), which is friendlier for scripting.

### Token metrics

After each turn the playground reports:

* **`⏱ tok/s`** — output tokens per second of *model generation* (reasoning
  tokens included), with the output token count and generation time;
* **`⏣ context`** — the size of the last prompt (the current context) against
  the model's context window, so you can watch it grow as the conversation and
  tool output accumulate;
* **`Σ session`** — cumulative billed input/output tokens and the average
  throughput for the whole session.

Usage is read from DeepSeek's streamed `usage` (the models are built with
`stream_usage=True`). The context window is auto-detected for known DeepSeek
models and can be overridden with `LLM_CONTEXT_WINDOW`. Hide the block with
`--no-metrics`.

### Markdown rendering

Assistant replies are rendered as **Markdown** in the terminal — headings,
lists, tables, block quotes, and syntax-highlighted code blocks:

```text
assistant ›
Summary

I created /home/agent/workspace/primes.py and ran it.

 • It prints the first 10 primes
 • Uses a simple trial-division check

 def is_prime(n: int) -> bool:
     return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))

▌ Verified by running python3 primes.py.
```

On an interactive terminal the Markdown streams live as tokens arrive. When
output is piped (e.g. `| tee log`), it falls back to plain text so logs stay
clean. Disable it with `--no-markdown` or `RENDER_MARKDOWN=false`.

## In-chat commands

| Command | Purpose |
|---|---|
| `/help` | list commands |
| `/exit`, `/quit` | leave (removes the sandbox unless `--keep`) |
| `/reset` | start a fresh conversation, keep the sandbox |
| `/sandbox` | show sandbox name/id/shape/TTL/working dir |
| `/ls [path]` | list files inside the sandbox |
| `/read <path>` | print a file from the sandbox |
| `/download <path> [name]` | copy a sandbox file to the local download dir |
| `/ttl` | show the cloud TTL/expiration |
| `/extend <duration>` | extend the TTL (e.g. `/extend 15m`) |
| `/reasoning [on\|off]` | toggle streaming the model's chain-of-thought |
| `/clear` | clear the terminal |

Anything else is sent to the agent.

## Configuration (`.env`)

Loaded in order: `.env`, then `.env.local` (overrides, git-ignored). CLI flags
override env. See `.env.example` for the full, commented list.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `deepseek` | `deepseek` (official API) or `openai` (any OpenAI-compatible endpoint) |
| `LLM_MODEL` | `deepseek-flash` | Model name |
| `LLM_API_KEY` | — | API key (falls back to `DEEPSEEK_API_KEY` / `OPENAI_API_KEY`) |
| `LLM_BASE_URL` | `https://api.deepseek.com` | API base URL |
| `LLM_THINKING` | `enabled` | `enabled` / `disabled` |
| `LLM_REASONING_EFFORT` | `high` | `low` / `medium` / `high` / `max` |
| `LLM_CONTEXT_WINDOW` | auto | context window in tokens for the usage % display |
| `AGENT_SYSTEM_PROMPT` | — | extra system instructions appended to the default |
| `AGENT_RECURSION_LIMIT` | `60` | max agent steps per turn |
| `AGENT_SHOW_REASONING` | `false` | stream reasoning content |
| `AGENT_SHOW_METRICS` | `true` | show the per-turn tok/s + context line |
| `RENDER_MARKDOWN` | `true` | render assistant replies as Markdown |
| `SBX_CLOUD` | `true` | `true` = billable cloud; `false` = local microVM |
| `SBX_SHAPE` | `micro` | `micro` / `small` / `medium` / `large` / `xl` |
| `SBX_TTL` | `30m` | cloud TTL before deletion |
| `SBX_TIMEOUT` | `120` | per-command timeout (seconds) |
| `SBX_KEEP` | `false` | keep the sandbox after exit (**still billable**) |
| `SBX_YES` | `false` | skip the creation confirmation |
| `DOWNLOAD_DIR` | `sandbox-downloads` | where `/download` writes |

Useful flags: `--check`, `--local` (no cloud cost), `--shape`, `--ttl`,
`--keep`, `--yes`, `--show-reasoning`, `--no-metrics`, `--context-window`,
`--no-markdown`, `--plain`, `--model`, `--base-url`, `--no-color`.

### Using a different OpenAI-compatible gateway

```dotenv
LLM_PROVIDER=openai
LLM_MODEL=cmc/deepseek/deepseek-v4.1-flash
LLM_BASE_URL=https://your-gateway.example/v1
LLM_API_KEY=sk-...
```

## How it works

```text
chat_playground.py
  └─ create_deep_agent(model=…, backend=SbxSandbox(cloud=True), checkpointer=InMemorySaver())
       ├─ model  : ChatDeepSeek (thinking mode) or ChatOpenAI
       └─ backend: SbxSandbox  ──sbx ──▶ Docker Cloud Sandbox microVM
                    execute / read / write / edit / ls / glob / grep

chat_playground.TurnRenderer  ──drives──▶  OutputSink
                                             ├─ Console      (plain REPL + piped output)
                                             └─ chat_tui     (Textual full-screen app)
```

* `SbxSandbox` implements Deep Agents' sandbox protocol; every filesystem and
  shell tool is routed through it, so nothing touches your host.
* A `TurnRenderer` consumes the graph's `messages` + `updates` streams: assistant
  text streams live, each tool call/result is rendered as it happens, and token
  usage is turned into tok/s + context metrics. It writes to an `OutputSink`, so
  the plain REPL and the TUI share one code path and differ only in presentation.
* The TUI runs the agent in a Textual thread worker and marshals every UI update
  back to the app thread (`call_from_thread`), keeping widget access single-threaded.
* An in-memory checkpointer keeps conversation history across turns.
* **DeepSeek thinking mode** requires the previous turns' `reasoning_content` to
  be echoed back whenever tools are used, or the API returns 400. LangChain's
  OpenAI converter drops it, so `ThinkingChatDeepSeek` re-injects it.

The TypeScript version mirrors this shape: `src/sbx-sandbox.ts` extends the JS
`BaseSandbox` (three primitives: `execute`, `uploadFiles`, `downloadFiles`) and the
Ink TUI shares the same `OutputSink` plumbing as its console. See
[`ts/README.md`](ts/README.md).

## Cost safety

* cheapest `micro` shape by default, short TTL (`30m`, delete on timeout);
* confirmation prompt before creating anything (`--yes` to skip);
* `finally`-block cleanup, so Ctrl-C still removes the sandbox;
* `--local` runs against a local microVM instead of the cloud (no cloud cost);
* `/ttl` and `/extend` let you watch and adjust the lifetime mid-session.

## cloud_playground.py

The non-interactive checker:

```bash
uv run cloud_playground.py --dry-run   # offline shape checks, no login, no cost
uv run cloud_playground.py             # full run, prompts first (billable)
uv run cloud_playground.py --yes       # non-interactive
```

It validates auth/listing, create/exec, `python3`, command timeout, large-output
bounding, a network-egress probe, `write`/`read`/`edit`/`ls`/`grep`/`glob`, a
1 MiB binary round-trip, TTL inspect/extend, and removal — plus an optional real
agent turn with `--agent --model <provider:model>` (using a model whose API key
is present in your environment).

## Prerequisites

- Python **3.12+**
- [Bun](https://bun.sh) **1.2+** for the TypeScript playground
- [`sbx` CLI](https://docs.docker.com/ai/sandboxes/) installed and logged in
  (`sbx login`)
- a DeepSeek (or other) API key

## Development

```bash
make help        # list all targets
make sync        # install Python runtime + dev dependencies (uv sync)
make verify      # what CI runs for Python: lint + mypy + tests

make ts-sync     # install TypeScript dependencies (bun install)
make ts-verify   # what CI runs for TypeScript: biome + tsc + bun test
make verify-all  # both suites
```

Individual Python targets: `make lint`, `make fmt`, `make typecheck`, `make test`,
`make check`, `make chat`, `make cloud`. TypeScript equivalents are prefixed with
`ts-`: `make ts-lint`, `make ts-fmt`, `make ts-typecheck`, `make ts-test`,
`make ts-check`, `make ts-chat`. `make clean` clears both.

Tooling lives in `pyproject.toml` (`[dependency-groups] dev`, ruff, pytest, mypy),
`ts/biome.json`, and `ts/tsconfig.json`. Every test suite is fully **offline** — they
use pure helpers, in-memory fakes, and scripted models with in-memory backends, so
they never touch the network or create a cloud sandbox. The Python TUI is driven
headlessly via Textual's `run_test`; the Ink TUI is exercised through its
`dispatchLine`/`TuiSink` seam. CI runs the Python checks on 3.12–3.14 and the
TypeScript checks on Bun.

## Related

- Backend library: <https://github.com/restuhaqza/deepagents-sbx>
- Deep Agents (Python): <https://github.com/langchain-ai/deepagents>
- Deep Agents (JS): <https://github.com/langchain-ai/deepagentsjs>
- Ink: <https://github.com/vadimdemedes/ink>
- Docker Sandboxes docs: <https://docs.docker.com/ai/sandboxes/>
- DeepSeek API docs: <https://api-docs.deepseek.com/>

## License

MIT — see [LICENSE](LICENSE).
