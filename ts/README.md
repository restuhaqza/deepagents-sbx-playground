# deepagents-sbx playground — TypeScript / Bun

The TypeScript twin of the Python playground. Same job: talk to a coding agent whose
tools (`execute`, `read_file`, `write_file`, `edit_file`, `ls`, `glob`, `grep`) all
run **inside a Docker Cloud Sandbox microVM** — never on your machine.

It reads the *same* `.env` and accepts the *same* flags as
[`chat_playground.py`](../chat_playground.py), so you can switch between the two freely.

```bash
bun install
cp ../.env .env   # or pass --env-file ../.env to every command
bun run check     # validate config + `sbx` auth, creates nothing
bun run start     # full-screen Ink TUI (prompts before creating the sandbox)
bun run start -- --plain   # inline REPL instead
```

> Cloud sandboxes are **billable**. Defaults are the cheapest `micro` shape, a 30m TTL,
> and removal on exit — including on Ctrl-C.

## How it differs from the Python version

| | Python | TypeScript (this) |
|---|---|---|
| Agent runtime | `deepagents` (PyPI) | `deepagents` (npm 1.14.1) |
| Sandbox backend | `deepagents-sbx`'s `SbxSandbox` | [`src/sbx-sandbox.ts`](src/sbx-sandbox.ts) — `SbxSandbox extends BaseSandbox` |
| Chat model | `langchain-deepseek` `ChatDeepSeek` | `@langchain/deepseek` `ChatDeepSeek` |
| TUI | Textual | [Ink](https://github.com/vadimdemedes/ink) |
| Metrics / Markdown | Rich | built in (`src/metrics.ts`, `src/markdown.ts`) |

`BaseSandbox` (JS) already implements the filesystem tools on top of three primitives,
so the backend only supplies:

- `execute` → `sbx exec`,
- `uploadFiles` → stage locally, then `sbx cp` per file,
- `downloadFiles` → `sbx cp` per file into a temp dir, then read.

## Layout

```text
src/
  index.ts        entrypoint: flags, .env, confirm, sandbox lifecycle
  config.ts       env + CLI resolution (same names/defaults as Python)
  model.ts        ChatDeepSeek / ChatOpenAI construction
  sbx-cli.ts      typed wrapper around the `sbx` CLI
  sbx-sandbox.ts  Deep Agents backend (BaseSandbox) backed by `sbx`
  renderer.ts     streams a turn into an OutputSink
  console.ts      plain-terminal sink
  tui.tsx         Ink app + TuiSink + dispatchLine
  commands.ts     slash commands (/help, /ls, /download, …)
  metrics.ts      turn/session token + timing metrics
  markdown.ts     terminal Markdown rendering
  sink.ts         the OutputSink interface
  checks.ts       the --check pass
tests/            offline bun:test suites (no network, no sandbox)
scripts/          manual smoke tests (local sandbox / headless TUI)
```

## Configuration

Everything comes from the repo's `.env` — see [`../.env.example`](../.env.example).
Keys used here: `LLM_*`, `AGENT_*`, `SBX_*`, `RENDER_MARKDOWN`, `NO_COLOR`, `DOWNLOAD_DIR`.

CLI flags mirror the Python script: `--check`, `--plain`, `--env-file`, `--provider`,
`--model`, `--shape`, `--ttl`, `--local`, `--keep`, `--yes`, `--no-metrics`,
`--no-markdown`, `--help`.

## Development

```bash
bun run lint       # biome check
bun run fmt        # biome check --write
bun run typecheck  # tsc --noEmit
bun test           # offline tests
bun run verify     # lint + typecheck + test
```

From the repo root, `make ts-verify` runs the same, and `make verify-all` runs both
the Python and TypeScript suites.

The smoke tests are manual and need `sbx`:

```bash
bun run scripts/smoke-local.ts    # real local microVM, scripted model, self-cleaning
bun run scripts/smoke-tui.tsx     # mounts the Ink app against a fake sandbox
bun run scripts/smoke-confirm.ts  # the billable-creation prompt resolves (pty)
```

## Troubleshooting

**The prompt looks like it hangs.** It does not: it is waiting for a keypress. Answer
with `y`/`n` and Enter, or pass `--yes` to skip it. `scripts/smoke-confirm.ts` guards
this path with a regression test.

**`bun run start` finds no `.env`.** The playground loads `.env` and `.env.local` from
the *current directory*. Either `cp ../.env ts/.env` (as above) or pass
`bun run start -- --env-file ../.env`.
