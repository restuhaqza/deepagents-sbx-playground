# deepagents-sbx-playground

A runnable playground for the **Docker Cloud Sandboxes** path of
[`deepagents-sbx`](https://pypi.org/project/deepagents-sbx/).

`cloud_playground.py` drives real cloud sandboxes through the package and prints
a PASS/FAIL report — useful for verifying a new `sbx` release, a new
`deepagents-sbx` version, or a Docker account's cloud setup.

## What it checks

| Group | Checks |
|---|---|
| offline | `sbx` present, every billable shape resolves, an invalid shape is rejected *before* any API call |
| cloud | auth + listing, create, exec basics, `python3`, command timeout (remote kill), large-output bounding, network-egress probe, `write`/`read`/`edit`/`ls`/`grep`/`glob`, a 1 MiB binary round-trip, TTL inspect + extend, remove |
| optional | one real Deep Agents turn (`--agent`) |

Cloud sandboxes are **billable**, so the script is built to be safe:

- it defaults to the cheapest `micro` shape with a short TTL (`10m`, delete on timeout) and `auto_remove=True`;
- it deletes the sandbox in a `finally` block, so Ctrl-C still cleans up;
- it refuses to create anything without an interactive confirmation (or `--yes`).

## Prerequisites

```bash
sbx login
sbx --cloud policy init balanced   # optional; cloud egress defaults to deny-all
```

## Run

With [uv](https://docs.astral.sh/uv/) (creates `.venv`, installs deps):

```bash
uv run cloud_playground.py --dry-run   # offline shape checks, no login, no cost
uv run cloud_playground.py             # full run, prompts before creating (billable)
uv run cloud_playground.py --yes       # non-interactive
```

With pip:

```bash
python -m venv .venv && . .venv/bin/activate
pip install deepagents-sbx deepagents
python cloud_playground.py --dry-run
```

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--shape` | `micro` | Billable shape: `micro` / `small` / `medium` / `large` / `xl` |
| `--ttl` | `10m` | Sandbox TTL (cost control) |
| `--name` | `dagsbx-playground-<pid>` | Sandbox name |
| `--timeout` | `60` | Per-command timeout in seconds |
| `--keep` | off | Keep the sandbox instead of removing it (**still billable**) |
| `--yes` | off | Skip the confirmation prompt |
| `--dry-run` | off | Offline checks only; never talks to the cloud |
| `--json` | off | Print the full report as JSON |
| `--agent` | off | Also run one real Deep Agents turn |
| `--model` | `anthropic:claude-sonnet-4-5` | Model for `--agent` |

## Notes

- The **network egress probe** is informational: with the default `deny-all`
  cloud policy it reports `egress blocked by policy` and does not fail the run.
- **Large output** is bounded differently in the cloud: a very chatty command
  fails with `RunExecSession: stream error: failed_precondition: requested
  output no longer retained` (server-side retention window) instead of being
  truncated at `max_output_bytes` as it is locally. Redirect large output to a
  file and `download_files()` it. The playground accepts either outcome.
- Exit code is `0` when every non-informational check passes, `1` otherwise (or
  when aborted at the prompt).

## Related

- Library / backend: <https://github.com/restuhaqza/deepagents-sbx>
- Docs: <https://docs.docker.com/ai/sandboxes/>

## License

MIT — see [LICENSE](LICENSE).
