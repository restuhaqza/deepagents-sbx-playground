# deepagents-sbx-playground

Runnable playgrounds for the **Docker Cloud Sandboxes** path of
[`deepagents-sbx`](https://github.com/restuhaqza/deepagents-sbx):

| Script | What it is |
|---|---|
| **`chat_playground.py`** | An interactive terminal chat with a Deep Agent whose tools (`execute`, `write_file`, `edit_file`, …) run **inside a Docker Cloud Sandbox microVM** — not on your machine. |
| **`cloud_playground.py`** | A non-interactive PASS/FAIL report that exercises the cloud backend end to end. |

The chat playground is the quickest way to *watch* an agent plan, run code, and
edit files inside a disposable sandbox. It defaults to DeepSeek's official API
(`deepseek-flash` = **DeepSeek-V4.1-Flash**) and is configured entirely through
a `.env` file.

> Cloud sandboxes are **billable**. Both scripts default to the cheapest `micro`
> shape, a short TTL, `auto_remove=True`, and clean up in a `finally` block, so
> Ctrl-C still tears everything down.

## Quick start (chat)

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
pip install -r <(uv export --no-hashes)   # or: pip install deepagents deepagents-sbx langchain-deepseek langchain-openai python-dotenv
python chat_playground.py --check
```

### A typical session

```text
you › write a Python script that prints the first 10 primes, then run it

assistant › I'll create the script and run it.
  ⚙ write_file {"file_path": "/home/agent/workspace/primes.py", "content": "..."}
     ↳ Updated file /home/agent/workspace/primes.py [write_file]
  ⚙ execute {"command": "python3 /home/agent/workspace/primes.py"}
     ↳ 2 3 5 7 11 13 17 19 23 29

assistant › Done — created /home/agent/workspace/primes.py and it prints 2 3 5 7 11 13 17 19 23 29.
  tokens: in=1530 out=212 total=1742
```

Everything the agent does happens inside the sandbox. Use `/download` to pull a
file out for inspection.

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
| `AGENT_SYSTEM_PROMPT` | — | extra system instructions appended to the default |
| `AGENT_RECURSION_LIMIT` | `60` | max agent steps per turn |
| `AGENT_SHOW_REASONING` | `false` | stream reasoning content |
| `SBX_CLOUD` | `true` | `true` = billable cloud; `false` = local microVM |
| `SBX_SHAPE` | `micro` | `micro` / `small` / `medium` / `large` / `xl` |
| `SBX_TTL` | `30m` | cloud TTL before deletion |
| `SBX_TIMEOUT` | `120` | per-command timeout (seconds) |
| `SBX_KEEP` | `false` | keep the sandbox after exit (**still billable**) |
| `SBX_YES` | `false` | skip the creation confirmation |
| `DOWNLOAD_DIR` | `sandbox-downloads` | where `/download` writes |

Useful flags: `--check`, `--local` (no cloud cost), `--shape`, `--ttl`,
`--keep`, `--yes`, `--show-reasoning`, `--model`, `--base-url`, `--no-color`.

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
```

* `SbxSandbox` implements Deep Agents' sandbox protocol; every filesystem and
  shell tool is routed through it, so nothing touches your host.
* A `TurnRenderer` consumes the graph's `messages` + `updates` streams: assistant
  text streams live, and each tool call/result is printed as it happens.
* An in-memory checkpointer keeps conversation history across turns.
* **DeepSeek thinking mode** requires the previous turns' `reasoning_content` to
  be echoed back whenever tools are used, or the API returns 400. LangChain's
  OpenAI converter drops it, so `ThinkingChatDeepSeek` re-injects it.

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
- [`sbx` CLI](https://docs.docker.com/ai/sandboxes/) installed and logged in
  (`sbx login`)
- a DeepSeek (or other) API key

## Related

- Backend library: <https://github.com/restuhaqza/deepagents-sbx>
- Deep Agents: <https://github.com/langchain-ai/deepagents>
- Docker Sandboxes docs: <https://docs.docker.com/ai/sandboxes/>
- DeepSeek API docs: <https://api-docs.deepseek.com/>

## License

MIT — see [LICENSE](LICENSE).
