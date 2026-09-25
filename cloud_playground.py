#!/usr/bin/env python3
"""Cloud sandbox playground for ``deepagents-sbx``.

Exercises the Docker **Cloud** Sandboxes path (``sbx --cloud``) end to end and
prints a PASS/FAIL report:

* **offline** -- cloud shape validation (no API call, no cost)
* **cloud**   -- auth + listing, create, exec, ``python3``, command timeout,
  large-output bounding, network-egress probe, file ops
  (write/read/edit/ls/grep/glob), a 1 MiB binary round-trip, TTL
  inspect/extend, remove
* **optional** -- a real Deep Agents run with ``--agent`` (needs a model and
  its API key)

Safety
------
Cloud sandboxes are **billable**. This script creates the cheapest ``micro``
shape with a short TTL (``10m``, delete on timeout), ``auto_remove=True``, and
deletes it in a ``finally`` block -- so it is torn down even on Ctrl-C. A
confirmation prompt guards every run; pass ``--yes`` to skip it (e.g. in
scripted use).

Usage
-----
    # offline only -- no login, no cost
    uv run cloud_playground.py --dry-run

    # full cloud run on the cheapest shape
    uv run cloud_playground.py --yes

    # a specific shape, keep the sandbox for manual poking
    uv run cloud_playground.py --shape small --ttl 15m --keep

    # include an actual agent turn
    uv run cloud_playground.py --yes --agent --model anthropic:claude-sonnet-4-5
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent

try:
    import deepagents_sbx  # noqa: F401
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(
        "deepagents-sbx is not installed. From this directory run `uv run cloud_playground.py` "
        "(or `pip install deepagents-sbx`)."
    ) from exc

from deepagents_sbx import (
    CLOUD_SHAPES,
    CliSbxTransport,
    SbxError,
    SbxSandbox,
    SbxShapeError,
    resolve_cloud_shape,
)

PASS, FAIL, SKIP, INFO, WARN = "PASS", "FAIL", "SKIP", "INFO", "WARN"

_COLOR = {
    PASS: "\033[32m",
    FAIL: "\033[31m",
    SKIP: "\033[90m",
    INFO: "\033[36m",
    WARN: "\033[33m",
}
_RESET = "\033[0m"
_BOLD = "\033[1m"

_TIMEOUT_HOST_GRACE = 4.0
"""A 1s remote timeout should return well within this many seconds on the host."""

_NOISY_OUTPUT_BYTES = 2_000_000
"""Size of the noisy command's output; far beyond the client cap (512 KB)."""

_EGRESS_PROBE = """\
import urllib.request

try:
    with urllib.request.urlopen("https://pypi.org/simple/", timeout=5) as resp:
        print("HTTP", resp.status)
except Exception as exc:  # report, never raise
    print("BLOCKED", type(exc).__name__, exc)
"""


@dataclass
class CheckResult:
    """One playground check and its outcome."""

    name: str
    status: str
    detail: str = ""
    seconds: float = 0.0


@dataclass
class Playground:
    """Runs the cloud checks and renders the report."""

    args: argparse.Namespace
    results: list[CheckResult] = field(default_factory=list)
    failures: int = 0
    sandbox: SbxSandbox | None = None
    removed: bool = False
    info: dict[str, Any] = field(default_factory=dict)

    # -- rendering ---------------------------------------------------------

    @property
    def tty(self) -> bool:
        return sys.stdout.isatty()

    def _paint(self, status: str) -> str:
        if not self.tty:
            return status
        return f"{_COLOR.get(status, '')}{status}{_RESET}"

    def _title(self, text: str) -> None:
        prefix = _BOLD if self.tty else ""
        suffix = _RESET if self.tty else ""
        print(f"\n{prefix}{text}{suffix}")

    def _print_result(self, result: CheckResult) -> None:
        tag = self._paint(f"[{result.status}]")
        line = f"  {tag} {result.name}  ({result.seconds:.2f}s)"
        if result.detail:
            line += f"\n        {result.detail}"
        print(line)

    def check(self, name: str, fn: Callable[[], str | None], *, informational: bool = False) -> CheckResult:
        """Run ``fn`` and record PASS/FAIL (or INFO/WARN when informational)."""
        started = time.perf_counter()
        try:
            detail = fn() or ""
            status = INFO if informational else PASS
        except Exception as exc:  # a failed check must not stop the run
            status = WARN if informational else FAIL
            detail = f"{type(exc).__name__}: {exc}"
        result = CheckResult(name=name, status=status, detail=str(detail), seconds=time.perf_counter() - started)
        self.results.append(result)
        self._print_result(result)
        if result.status == FAIL:
            self.failures += 1
        return result

    # -- offline -----------------------------------------------------------

    def _offline_checks(self) -> None:
        self._title("Offline checks (no API calls, no cost)")
        self.check("sbx CLI present", self._check_cli)
        self.check("cloud shapes resolve", self._check_shapes)
        self.check("invalid shape rejected", self._check_invalid_shape)
        self.check("selected target shape", self._check_target)

    @staticmethod
    def _check_cli() -> str:
        if shutil.which("sbx") is None:
            raise SbxError("'sbx' was not found on PATH; install Docker Sandboxes first.")
        out = subprocess.run(["sbx", "version"], capture_output=True, text=True, check=False, timeout=30)
        text = (out.stdout or out.stderr).strip()
        return text.splitlines()[0] if text else "(no version output)"

    @staticmethod
    def _check_shapes() -> str:
        resolved = {name: resolve_cloud_shape(cpus, f"{mib}m") for name, (cpus, mib) in CLOUD_SHAPES.items()}
        if set(resolved.values()) != set(CLOUD_SHAPES):
            raise SbxError(f"shape round-trip mismatch: {resolved}")
        rendered = ", ".join(f"{name} ({cpus}vCPU/{mib}MiB)" for name, (cpus, mib) in CLOUD_SHAPES.items())
        return f"shapes resolve: {rendered}"

    @staticmethod
    def _check_invalid_shape() -> str:
        try:
            resolve_cloud_shape(3, "8g")
        except SbxShapeError as exc:
            return f"rejected 3 vCPU/8g before any API call: {exc}"
        raise SbxError("expected SbxShapeError for 3 vCPU/8g")

    def _check_target(self) -> str:
        cpus, mib = CLOUD_SHAPES[self.args.shape]
        self.info["shape"] = self.args.shape
        self.info["cpus"] = cpus
        self.info["memory_mib"] = mib
        return f"target = {self.args.shape} ({cpus} vCPU / {mib} MiB), ttl={self.args.ttl}, on_timeout=delete"

    # -- cloud: connect ----------------------------------------------------

    def _connect(self) -> SbxSandbox | None:
        self._title("Cloud checks (billable; cleaned up at the end)")
        transport = CliSbxTransport(cloud=True)

        def auth() -> str:
            infos = transport.list()
            self.info["sandboxes_before"] = len(infos)
            return f"authenticated; {len(infos)} cloud sandbox(es) currently exist"

        def remove_stale() -> str:
            transport.remove(self.args.name, force=True)
            return f"removed stale {self.args.name!r}"

        def create() -> str:
            cpus, mib = CLOUD_SHAPES[self.args.shape]
            sandbox = SbxSandbox(
                name=self.args.name,
                cloud=True,
                cpus=cpus,
                memory=f"{mib}m",
                ttl=self.args.ttl,
                on_timeout="delete",
                timeout=self.args.timeout,
                auto_remove=True,
            )
            self.sandbox = sandbox
            self.info["sandbox_name"] = sandbox.name
            self.info["sandbox_id"] = sandbox.id
            return f"created {sandbox.name!r} (id={sandbox.id}, cloud={sandbox.cloud})"

        if self.check("cloud auth + list", auth).status == FAIL:
            return None
        if any(info.name == self.args.name for info in transport.list()):
            self.check("remove stale sandbox with same name", remove_stale)
        if self.check("create cloud sandbox", create).status == FAIL:
            return None
        return self.sandbox

    # -- cloud: execute ----------------------------------------------------

    def _exec_checks(self, sandbox: SbxSandbox) -> None:
        ws = sandbox.working_dir
        self.info["working_dir"] = ws

        def basics() -> str:
            result = sandbox.execute("set -e; echo arch=$(uname -m); echo user=$(id -un); echo pwd=$(pwd)")
            if result.exit_code != 0:
                raise SbxError(f"exit_code={result.exit_code}: {result.output.strip()}")
            return result.output.strip().replace("\n", " | ")

        def python3() -> str:
            result = sandbox.execute("python3 --version")
            if result.exit_code != 0 or "Python 3" not in result.output:
                raise SbxError(f"exit_code={result.exit_code}: {result.output.strip()}")
            return result.output.strip()

        def timeout() -> str:
            started = time.perf_counter()
            result = sandbox.execute("sleep 5; echo should-not-print", timeout=1)
            elapsed = time.perf_counter() - started
            if result.exit_code is not None:
                raise SbxError(f"expected exit_code=None on timeout, got {result.exit_code}: {result.output.strip()}")
            if "timed out" not in result.output.lower():
                raise SbxError(f"timeout message missing: {result.output.strip()!r}")
            if elapsed > _TIMEOUT_HOST_GRACE:
                raise SbxError(f"host returned after {elapsed:.1f}s; remote kill did not fire")
            return f"killed after {elapsed:.2f}s; exit_code=None (agent loop survives)"

        def truncation() -> str:
            result = sandbox.execute(f"yes A | head -c {_NOISY_OUTPUT_BYTES}")
            size = len(result.output)
            if size >= _NOISY_OUTPUT_BYTES:
                raise SbxError(f"the full 2 MB output was buffered ({size} bytes); no cap engaged")
            if result.truncated:
                return f"client cap hit: {size} bytes returned (truncated=True, exit_code={result.exit_code})"
            text = result.output.lower()
            if result.exit_code not in (0, None) and ("stream error" in text or "no longer retained" in text):
                return (
                    f"cloud server-side stream limit hit before the client cap: {size} bytes, "
                    f"exit_code={result.exit_code}. Redirect large output to a file instead (see docs)."
                )
            raise SbxError(
                f"unexpected result: exit_code={result.exit_code}, truncated={result.truncated}, bytes={size}"
            )

        def egress() -> str:
            sandbox.write(f"{ws}/egress_probe.py", _EGRESS_PROBE)
            result = sandbox.execute(f"python3 {ws}/egress_probe.py", timeout=20)
            line = result.output.strip().splitlines()[-1] if result.output.strip() else "(no output)"
            self.info["egress"] = line
            if line.startswith("HTTP"):
                return f"egress allowed: {line}"
            return f"egress blocked by policy (default deny-all): {line}"

        self.check("exec basics (uname/id/pwd)", basics)
        self.check("python3 present (Python backend requirement)", python3)
        self.check("command timeout kills the remote process", timeout)
        self.check("large output stays bounded (cap or cloud stream limit)", truncation)
        self.check("network egress probe", egress, informational=True)

    # -- cloud: files ------------------------------------------------------

    def _file_checks(self, sandbox: SbxSandbox, ws: str) -> None:
        def write() -> str:
            response = sandbox.write(f"{ws}/hello.txt", "hello from deepagents-sbx cloud playground\n")
            if response.error:
                raise SbxError(str(response.error))
            return f"wrote {ws}/hello.txt"

        def read() -> str:
            response = sandbox.read(f"{ws}/hello.txt")
            if response.error or response.file_data is None:
                raise SbxError(str(response.error or "no file_data"))
            content = response.file_data["content"]
            if "cloud playground" not in content:
                raise SbxError(f"unexpected content: {content!r}")
            return f"read {response.total_lines} line(s): {content.strip()!r}"

        def edit() -> str:
            response = sandbox.edit(f"{ws}/hello.txt", "cloud playground", "cloud sandbox")
            if response.error or not response.occurrences:
                raise SbxError(str(response.error or "no occurrences replaced"))
            return f"replaced {response.occurrences} occurrence(s)"

        def indexing() -> str:
            sandbox.write(f"{ws}/notes/a.md", "# A\ncloud sandbox note alpha\n")
            sandbox.write(f"{ws}/notes/b.md", "# B\ncloud sandbox note beta\n")
            listing = sandbox.ls(ws)
            if listing.error or not listing.entries:
                raise SbxError(str(listing.error or "empty ls"))
            names = {Path(entry["path"]).name for entry in listing.entries}
            if "hello.txt" not in names:
                raise SbxError(f"hello.txt missing from ls: {sorted(names)}")
            grep = sandbox.grep("cloud sandbox", path=ws)
            if grep.error or not grep.matches:
                raise SbxError(str(grep.error or "no grep matches"))
            glob = sandbox.glob("*.md", path=f"{ws}/notes")
            if glob.error or not glob.matches:
                raise SbxError(str(glob.error or "no glob matches"))
            return (
                f"ls saw {len(names)} entries; grep found {len(grep.matches)} match(es); "
                f"glob found {len(glob.matches)} file(s)"
            )

        def roundtrip() -> str:
            payload = secrets.token_bytes(1024 * 1024)
            remote = f"{ws}/blob.bin"
            upload = sandbox.upload_files([(remote, payload)])
            if upload[0].error:
                raise SbxError(f"upload: {upload[0].error}")
            download = sandbox.download_files([remote])
            if download[0].error:
                raise SbxError(f"download: {download[0].error}")
            if download[0].content != payload:
                raise SbxError("round-tripped bytes differ from the original")
            return f"{len(payload)} bytes round-tripped byte-for-byte via sbx cp"

        self.check("write file (BaseSandbox)", write)
        self.check("read file (BaseSandbox)", read)
        self.check("edit file (BaseSandbox)", edit)
        self.check("ls / grep / glob (BaseSandbox)", indexing)
        self.check("1 MiB binary upload/download round-trip", roundtrip)

    # -- cloud: TTL --------------------------------------------------------

    def _ttl_checks(self, sandbox: SbxSandbox) -> None:
        def ttl_read() -> str:
            ttl = sandbox.ttl()
            if not ttl:
                raise SbxError("ttl() returned nothing")
            self.info["ttl_initial"] = ttl
            return json.dumps(ttl, default=str)

        def ttl_extend() -> str:
            extended = sandbox.extend_ttl("5m")
            if extended is None:
                raise SbxError("extend_ttl() returned nothing")
            self.info["ttl_extended"] = extended
            return json.dumps(extended, default=str)

        self.check("read TTL", ttl_read)
        self.check("extend TTL by 5m", ttl_extend)

    def _cloud_checks(self) -> bool:
        sandbox = self._connect()
        if sandbox is None:
            return False
        self._exec_checks(sandbox)
        self._file_checks(sandbox, sandbox.working_dir)
        self._ttl_checks(sandbox)
        return True

    # -- cloud: optional agent --------------------------------------------

    def _agent_check(self) -> None:
        self._title("Deep Agents run (--agent)")
        sandbox = self.sandbox
        if sandbox is None:
            self.check("deep agent turn", lambda: _raise(SbxError("no sandbox was created")))
            return

        def run_agent() -> str:
            agent = create_deep_agent(model=self.args.model, backend=sandbox)
            prompt = (
                "Create /home/agent/workspace/agent.txt containing the single line "
                "'hi from cloud'. Then run `cat` on it."
            )
            result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
            messages = result.get("messages", []) if isinstance(result, dict) else []
            last = getattr(messages[-1], "content", "") if messages else ""
            return f"agent replied: {str(last)[:200]!r}"

        self.check(f"agent turn ({self.args.model})", run_agent)

    # -- lifecycle ---------------------------------------------------------

    def _cleanup(self) -> None:
        sandbox = self.sandbox
        if sandbox is None:
            return
        if self.args.keep:
            self._title("Keeping the sandbox (--keep)")
            print(f"  remove it later with: sbx --cloud rm --force {sandbox.name}")
            return
        self._title("Cleanup")

        def remove() -> str:
            sandbox.remove()
            self.removed = True
            remaining = {info.name for info in CliSbxTransport(cloud=True).list()}
            if sandbox.name in remaining:
                raise SbxError(f"{sandbox.name!r} still present after remove()")
            return f"removed {sandbox.name!r}; it is gone from the cloud listing"

        self.check("remove sandbox", remove)

    def _summary(self) -> None:
        self._title("Summary")
        counts: dict[str, int] = {}
        for result in self.results:
            counts[result.status] = counts.get(result.status, 0) + 1
        rendered = "  ".join(
            self._paint(f"{status}:{counts[status]}") for status in (PASS, FAIL, WARN, INFO, SKIP) if status in counts
        )
        print(f"  {rendered}")
        if self.args.json:
            print(json.dumps({"results": [asdict(r) for r in self.results], "info": self.info}, indent=2, default=str))
        verdict = "FAILED" if self.failures else "OK"
        if self.tty:
            print(f"\n  {_COLOR[FAIL] if self.failures else _COLOR[PASS]}RESULT: {verdict}{_RESET}\n")
        else:
            print(f"\n  RESULT: {verdict}\n")

    # -- driver ------------------------------------------------------------

    def _banner(self) -> None:
        cpus, mib = CLOUD_SHAPES[self.args.shape]
        print("\n" + "=" * 72)
        print(" deepagents-sbx — Docker Cloud Sandboxes playground")
        print("=" * 72)
        print(f"  shape     : {self.args.shape} ({cpus} vCPU / {mib} MiB)")
        print(f"  ttl       : {self.args.ttl} (on timeout: delete)")
        print(f"  name      : {self.args.name}")
        print(f"  timeout   : {self.args.timeout}s per command")
        print(f"  on exit   : {'KEEP (--keep)' if self.args.keep else 'remove'}")
        print("  cost      : BILLABLE while the sandbox exists — hence the short TTL")

    def _confirm(self) -> bool:
        if self.args.yes:
            return True
        if not sys.stdin.isatty():
            print("\n  Refusing to create a billable cloud sandbox without a TTY. Re-run with --yes.")
            return False
        answer = input("\n  Create this billable cloud sandbox? [y/N] ").strip().lower()
        return answer in {"y", "yes"}

    def run(self) -> int:
        self._banner()
        self._offline_checks()
        if self.args.dry_run:
            self._title("Dry run (--dry-run): skipped every billable check")
            self._summary()
            return 0
        if not self._confirm():
            print("\n  Aborted — nothing was created.\n")
            return 1
        try:
            if self._cloud_checks() and self.args.agent:
                self._agent_check()
        finally:
            self._cleanup()
        self._summary()
        return 1 if self.failures else 0


def _raise(exc: Exception) -> str:
    """Tiny helper so a check body can raise inline."""
    raise exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exercise Docker Cloud Sandboxes through deepagents-sbx.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--shape", choices=sorted(CLOUD_SHAPES), default="micro", help="Billable cloud shape.")
    parser.add_argument("--ttl", default="10m", help="Sandbox TTL (cloud cost control).")
    parser.add_argument("--name", default=f"dagsbx-playground-{os.getpid()}", help="Sandbox name.")
    parser.add_argument("--timeout", type=int, default=60, help="Per-command timeout in seconds.")
    parser.add_argument("--keep", action="store_true", help="Keep the sandbox instead of removing it (still billable).")
    parser.add_argument("--yes", action="store_true", help="Skip the confirmation prompt.")
    parser.add_argument("--dry-run", action="store_true", help="Run offline checks only; never talks to the cloud.")
    parser.add_argument("--json", action="store_true", help="Print the full report as JSON.")
    parser.add_argument("--agent", action="store_true", help="Also run one real Deep Agents turn.")
    parser.add_argument("--model", default="anthropic:claude-sonnet-4-5", help="Model for --agent.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return Playground(args=args).run()


if __name__ == "__main__":
    raise SystemExit(main())
