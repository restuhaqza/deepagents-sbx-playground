#!/usr/bin/env python3
"""Interactive chat playground for **Docker Cloud Sandboxes** + Deep Agents.

This is a small, self-contained coding agent you can talk to from the terminal.
The twist: the agent's tools (``execute``, ``write_file``, ``edit_file``,
``read_file``, ``ls``, ``glob``, ``grep``) all run **inside a Docker Cloud
Sandbox microVM** via :mod:`deepagents_sbx`, not on your machine. It is meant
for poking at how a Deep Agent plans, executes code, and edits files inside a
disposable sandbox.

The model defaults to DeepSeek's official API (``deepseek-flash`` =
DeepSeek-V4.1-Flash) and every knob is configurable through a ``.env`` file.

Safety
------
Cloud sandboxes are **billable**. The playground:

* defaults to the cheapest ``micro`` shape with a short TTL (``30m``,
  delete-on-timeout) and ``auto_remove=True``;
* asks for confirmation before creating anything (``--yes``/``SBX_YES`` skips);
* removes the sandbox in a ``finally`` block, so Ctrl-C still cleans up.

Usage
-----
    cp .env.example .env    # then fill in LLM_API_KEY
    uv run chat_playground.py --check        # validate config, no cloud cost
    uv run chat_playground.py                # start chatting (prompts first)

Inside the chat, type ``/help`` for commands and ``/exit`` (or Ctrl-C) to leave.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI

try:
    from deepagents_sbx import (
        CLOUD_SHAPES,
        DEFAULT_WORKING_DIR,
        CliSbxTransport,
        SbxError,
        SbxSandbox,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - import-time guard
    raise SystemExit(
        "deepagents-sbx is not installed. From this directory run "
        "`uv run chat_playground.py` (or `pip install deepagents-sbx`)."
    ) from exc

try:
    from dotenv import load_dotenv
except ModuleNotFoundError as exc:  # pragma: no cover - import-time guard
    raise SystemExit("python-dotenv is not installed. Run `uv sync` first.") from exc

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ENV_FILES: tuple[str, ...] = (".env", ".env.local")
"""Loaded in order; ``.env.local`` overrides ``.env`` (and stays git-ignored)."""

PROVIDER_DEFAULTS: dict[str, tuple[str, str]] = {
    # provider -> (default model, default base url)
    "deepseek": ("deepseek-flash", "https://api.deepseek.com"),
    "openai": ("gpt-4.1-mini", "https://api.openai.com/v1"),
}

PROVIDER_KEY_ENV: dict[str, tuple[str, ...]] = {
    "deepseek": ("LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"),
    "openai": ("LLM_API_KEY", "OPENAI_API_KEY"),
}

DEFAULT_SYSTEM_PROMPT = """\
You are a coding agent running inside a disposable Docker Cloud Sandbox microVM.

- Every tool you have (execute, read_file, write_file, edit_file, ls, glob,
  grep) operates INSIDE the sandbox at {workdir} -- never on the user's host.
- Work in small, verifiable steps: inspect first, change one thing, then run a
  command or read the file back to prove it worked.
- After a change, state the exact sandbox path you touched and the command you
  used to verify it.
- Prefer python3 for scratch work. Keep shell commands non-interactive and
  bounded (avoid commands that never exit).
- Be concise. The user reads this in a terminal.
"""

_HELP = """\
Commands:
  /help                 show this help
  /exit, /quit          leave (removes the sandbox unless --keep)
  /reset                start a fresh conversation (keeps the sandbox)
  /sandbox              show sandbox name/id/shape/TTL/working dir
  /ls [path]            list files inside the sandbox
  /read <path>          print a file from the sandbox
  /download <path> [as] copy a sandbox file to the local download dir
  /ttl                  show the cloud sandbox TTL/expiration
  /extend <duration>    extend the TTL (e.g. /extend 15m)
  /reasoning [on|off]   toggle streaming the model's reasoning
  /clear                clear the terminal (keeps the conversation)
  /exit                 leave

Anything else is sent to the agent as a request."""


# ---------------------------------------------------------------------------
# Console helpers
# ---------------------------------------------------------------------------


class Console:
    """Tiny ANSI helper that no-ops when colour is disabled."""

    _ENABLED = sys.stdout.isatty()

    def __init__(self, *, no_color: bool = False) -> None:
        self.color = self._ENABLED and not no_color and os.environ.get("NO_COLOR") is None

    def paint(self, code: str, text: str) -> str:
        if not self.color:
            return text
        return f"\033[{code}m{text}\033[0m"

    def write(self, text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    def line(self, text: str = "") -> None:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()

    def rule(self, title: str = "") -> None:
        self.line(self.paint("90", "─" * 72))
        if title:
            self.line(self.paint("1", title))

    def info(self, text: str) -> None:
        self.line(self.paint("36", text))

    def ok(self, text: str) -> None:
        self.line(self.paint("32", text))

    def warn(self, text: str) -> None:
        self.line(self.paint("33", text))

    def error(self, text: str) -> None:
        self.line(self.paint("31", text))

    def dim(self, text: str) -> None:
        self.line(self.paint("90", text))


def _clip(text: str, limit: int) -> str:
    """Trim ``text`` to ``limit`` characters, noting how much was dropped."""
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\u2026 (+{len(text) - limit} chars)"


def _indent(text: str, prefix: str = "     ") -> str:
    return ("\n" + prefix).join(text.splitlines())


def _content_text(content: Any) -> str:
    """Flatten message content (str or list-of-blocks) into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return "" if content is None else str(content)


class ThinkingChatDeepSeek(ChatDeepSeek):
    """``ChatDeepSeek`` that echoes ``reasoning_content`` back to the API.

    DeepSeek's thinking mode requires the previous turns' ``reasoning_content``
    to be sent back **whenever tools are in play**, or the API rejects the
    request with a 400. LangChain's OpenAI converter drops unknown
    ``additional_kwargs``, so we re-inject them here, matching DeepSeek's
    documented tool-call contract.
    """

    def _get_request_payload(self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any) -> dict:  # type: ignore[override]
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        try:
            source = self._convert_input(input_).to_messages()
        except Exception:  # never break a request over reasoning echo
            return payload
        for src, dest in zip(source, payload.get("messages", []), strict=False):
            reasoning = (getattr(src, "additional_kwargs", None) or {}).get("reasoning_content")
            if reasoning and dest.get("role") == "assistant":
                dest["reasoning_content"] = reasoning
        return payload


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _env_str(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip()
    return value or default


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = _env_str(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str) -> float | None:
    value = _env_str(name)
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


@dataclass
class Config:
    """Resolved runtime configuration (env + CLI flags)."""

    # LLM
    provider: str
    model: str
    api_key: str | None
    base_url: str | None
    temperature: float | None
    reasoning_effort: str | None
    thinking: str
    # agent
    system_prompt: str
    recursion_limit: int
    show_reasoning: bool
    # sandbox
    cloud: bool
    shape: str
    ttl: str
    timeout: int
    agent: str
    name: str
    keep: bool
    yes: bool
    # ui
    no_color: bool
    download_dir: str
    env_files: list[str]

    @property
    def memory(self) -> str:
        _, mib = CLOUD_SHAPES[self.shape]
        return f"{mib}m"

    @property
    def cpus(self) -> int:
        cpus, _ = CLOUD_SHAPES[self.shape]
        return cpus

    @property
    def workdir(self) -> str:
        return DEFAULT_WORKING_DIR

    def resolved_system_prompt(self) -> str:
        base = DEFAULT_SYSTEM_PROMPT.format(workdir=self.workdir)
        extra = self.system_prompt.strip()
        return f"{base}\n{extra}" if extra else base


def load_environment(explicit: str | None = None) -> list[str]:
    """Load ``.env`` then ``.env.local`` (or an explicit file). Returns what loaded."""
    candidates = (explicit,) if explicit else ENV_FILES
    loaded: list[str] = []
    for index, name in enumerate(candidates):
        path = Path(name)
        if not path.is_file():
            continue
        # Later files (or an explicit one) win over earlier values.
        load_dotenv(path, override=bool(explicit) or index > 0)
        loaded.append(str(path))
    return loaded


def build_config(args: argparse.Namespace, env_files: list[str]) -> Config:
    provider = (args.provider or _env_str("LLM_PROVIDER", "deepseek") or "deepseek").lower()
    if provider not in PROVIDER_DEFAULTS:
        msg = f"Unsupported LLM_PROVIDER={provider!r}; choose from {sorted(PROVIDER_DEFAULTS)}."
        raise ValueError(msg)
    default_model, default_base = PROVIDER_DEFAULTS[provider]

    api_key: str | None = args.api_key
    if not api_key:
        for name in PROVIDER_KEY_ENV[provider]:
            api_key = _env_str(name)
            if api_key:
                break

    model = args.model or _env_str("LLM_MODEL", default_model) or default_model
    base_url = args.base_url or _env_str("LLM_BASE_URL", default_base) or default_base

    shape = args.shape or _env_str("SBX_SHAPE", "micro") or "micro"
    if shape not in CLOUD_SHAPES:
        msg = f"Unknown SBX_SHAPE={shape!r}; choose from {sorted(CLOUD_SHAPES)}."
        raise ValueError(msg)

    system_prompt = args.system_prompt or ""
    if args.system_prompt_file:
        system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8")
    if not system_prompt:
        system_prompt = _env_str("AGENT_SYSTEM_PROMPT", "") or ""

    return Config(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=args.temperature if args.temperature is not None else _env_float("LLM_TEMPERATURE"),
        reasoning_effort=args.reasoning_effort or _env_str("LLM_REASONING_EFFORT"),
        thinking=(args.thinking or _env_str("LLM_THINKING", "enabled") or "enabled").lower(),
        system_prompt=system_prompt,
        recursion_limit=args.recursion_limit or _env_int("AGENT_RECURSION_LIMIT", 60),
        show_reasoning=args.show_reasoning or _env_bool("AGENT_SHOW_REASONING", False),
        cloud=not args.local and _env_bool("SBX_CLOUD", True),
        shape=shape,
        ttl=args.ttl or _env_str("SBX_TTL", "30m") or "30m",
        timeout=args.timeout or _env_int("SBX_TIMEOUT", 120),
        agent=args.agent or _env_str("SBX_AGENT", "shell") or "shell",
        name=args.name or _env_str("SBX_NAME") or f"chat-playground-{uuid.uuid4().hex[:8]}",
        keep=args.keep or _env_bool("SBX_KEEP", False),
        yes=args.yes or _env_bool("SBX_YES", False),
        no_color=args.no_color or _env_bool("NO_COLOR", False),
        download_dir=args.download_dir or _env_str("DOWNLOAD_DIR", "sandbox-downloads") or "sandbox-downloads",
        env_files=env_files,
    )


# ---------------------------------------------------------------------------
# Model + agent construction
# ---------------------------------------------------------------------------


def build_model(cfg: Config) -> BaseChatModel:
    """Build the chat model for the configured provider."""
    if not cfg.api_key:
        msg = (
            f"No API key found for provider {cfg.provider!r}. Set LLM_API_KEY "
            f"(or one of {', '.join(PROVIDER_KEY_ENV[cfg.provider])}) in .env."
        )
        raise ValueError(msg)

    if cfg.provider == "deepseek":
        kwargs: dict[str, Any] = {
            "model": cfg.model,
            "api_key": cfg.api_key,
            "api_base": cfg.base_url,
            "max_retries": 2,
        }
        if cfg.reasoning_effort:
            kwargs["reasoning_effort"] = cfg.reasoning_effort
        if cfg.thinking in {"disabled", "off", "none"}:
            # DeepSeek thinking mode is on by default; tools still work either way.
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
            if cfg.temperature is not None:
                kwargs["temperature"] = cfg.temperature
        return ThinkingChatDeepSeek(**kwargs)

    openai_kwargs: dict[str, Any] = {
        "model": cfg.model,
        "api_key": cfg.api_key,
        "base_url": cfg.base_url,
        "max_retries": 2,
    }
    if cfg.temperature is not None:
        openai_kwargs["temperature"] = cfg.temperature
    return ChatOpenAI(**openai_kwargs)


def build_agent(cfg: Config, backend: SbxSandbox) -> Any:
    """Create the Deep Agent wired to the sandbox backend."""
    model = build_model(cfg)
    return create_deep_agent(
        model=model,
        backend=backend,
        system_prompt=cfg.resolved_system_prompt(),
        checkpointer=InMemorySaver(),
    )


# ---------------------------------------------------------------------------
# Streaming renderer
# ---------------------------------------------------------------------------


class TurnRenderer:
    """Render one agent turn: live assistant text, tool calls, tool results."""

    def __init__(self, console: Console, *, show_reasoning: bool, max_args: int = 600, max_result: int = 1400) -> None:
        self.console = console
        self.show_reasoning = show_reasoning
        self.max_args = max_args
        self.max_result = max_result
        self._text_open = False
        self._reasoning_open = False
        self._thinking_announced = False
        self._saw_activity = False
        self.usage: dict[str, Any] | None = None

    # -- state helpers ----------------------------------------------------

    def _close_text(self) -> None:
        if self._text_open:
            self.console.line()
            self._text_open = False

    def _close_reasoning(self) -> None:
        if self._reasoning_open:
            self.console.line()
            self._reasoning_open = False

    def _open_text(self) -> None:
        self._close_reasoning()
        if not self._text_open:
            self.console.write(self.console.paint("1;36", "assistant \u203a "))
            self._text_open = True

    # -- event handling ---------------------------------------------------

    def handle(self, mode: str, payload: Any) -> None:
        if mode == "messages":
            self._handle_message(*payload)
        elif mode == "updates":
            self._handle_update(payload)

    def _handle_message(self, message: Any, metadata: dict[str, Any]) -> None:
        node = (metadata or {}).get("langgraph_node")
        if node == "tools":
            self._close_text()
            self._close_reasoning()
            self._print_tool_result(message)
            return
        if node not in (None, "model"):
            return

        reasoning = ""
        extra = getattr(message, "additional_kwargs", None) or {}
        if isinstance(extra, dict):
            reasoning = extra.get("reasoning_content") or ""

        text = _content_text(getattr(message, "content", ""))
        if reasoning:
            self._emit_reasoning(reasoning)
        if text:
            self._open_text()
            self.console.write(text)
            self._saw_activity = True

    def _emit_reasoning(self, reasoning: str) -> None:
        if not self.show_reasoning:
            if not self._thinking_announced:
                self._close_text()
                self.console.line(self.console.paint("90", "  \U0001f9e0 thinking\u2026"))
                self._thinking_announced = True
            return
        if not self._reasoning_open:
            self._close_text()
            self.console.write(self.console.paint("90", "  \U0001f9e0 "))
            self._reasoning_open = True
        self.console.write(self.console.paint("90", reasoning))
        self._saw_activity = True

    def _handle_update(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        for node, update in payload.items():
            if not isinstance(update, dict) or node != "model":
                continue
            for message in update.get("messages", []) or []:
                usage = getattr(message, "usage_metadata", None)
                if usage:
                    self.usage = usage
                for call in getattr(message, "tool_calls", None) or []:
                    self._print_tool_call(call)

    # -- output -----------------------------------------------------------

    def _print_tool_call(self, call: dict[str, Any]) -> None:
        self._close_text()
        self._close_reasoning()
        self._thinking_announced = False
        name = call.get("name", "tool")
        args = call.get("args", {})
        try:
            rendered = json.dumps(args, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            rendered = str(args)
        header = self.console.paint("35", f"  \u2699 {name}")
        self.console.line(f"{header} {self.console.paint('90', _clip(rendered, self.max_args))}")
        self._saw_activity = True

    def _print_tool_result(self, message: Any) -> None:
        name = getattr(message, "name", None)
        text = _content_text(getattr(message, "content", "")).strip()
        if not text:
            text = "(no output)"
        clipped = _clip(text, self.max_result)
        label = self.console.paint("32", "     \u21b3 ")
        suffix = f" {self.console.paint('90', f'[{name}]')}" if name else ""
        self.console.line(label + self.console.paint("90", _indent(clipped)) + suffix)
        self._saw_activity = True

    def finish(self) -> None:
        self._close_text()
        self._close_reasoning()
        if not self._saw_activity:
            self.console.dim("  (the agent produced no visible output)")
        if self.usage:
            prompt = self.usage.get("input_tokens")
            completion = self.usage.get("output_tokens")
            total = self.usage.get("total_tokens")
            self.console.dim(f"  tokens: in={prompt} out={completion} total={total}")


# ---------------------------------------------------------------------------
# Sandbox lifecycle
# ---------------------------------------------------------------------------


def create_sandbox(cfg: Config, console: Console) -> SbxSandbox:
    target = "cloud" if cfg.cloud else "local"
    console.info(
        f"Creating {target} sandbox {cfg.name!r} ({cfg.shape}: {cfg.cpus} vCPU / {cfg.memory}, ttl={cfg.ttl}) \u2026"
    )
    try:
        sandbox = SbxSandbox(
            name=cfg.name,
            agent=cfg.agent,
            cloud=cfg.cloud,
            cpus=cfg.cpus if cfg.cloud else None,
            memory=cfg.memory if cfg.cloud else None,
            ttl=cfg.ttl if cfg.cloud else None,
            on_timeout="delete" if cfg.cloud else None,
            timeout=cfg.timeout,
            auto_remove=True,
        )
    except SbxError as exc:
        console.error(f"Could not create the sandbox: {exc}")
        console.warn("Hint: run `sbx login` and, for cloud, `sbx --cloud policy init balanced`.")
        raise
    console.ok(f"Sandbox ready: {sandbox.name} (id={sandbox.id}, working dir={sandbox.working_dir})")
    return sandbox


def cleanup(sandbox: SbxSandbox | None, cfg: Config, console: Console) -> None:
    if sandbox is None:
        return
    if cfg.keep:
        console.warn(f"Keeping sandbox {sandbox.name!r} (--keep). It is still billable.")
        console.dim(f"  remove later: sbx {'--cloud ' if cfg.cloud else ''}rm --force {sandbox.name}")
        return
    console.info(f"Removing sandbox {sandbox.name!r} \u2026")
    try:
        sandbox.remove()
        console.ok("Sandbox removed.")
    except Exception as exc:  # cleanup must never mask the real error
        console.warn(f"Could not remove sandbox {sandbox.name!r}: {exc}")
        console.dim(f"  remove it manually: sbx {'--cloud ' if cfg.cloud else ''}rm --force {sandbox.name}")


# ---------------------------------------------------------------------------
# Slash commands
# ---------------------------------------------------------------------------


def _print_entry(entry: Any) -> str:
    if isinstance(entry, dict):
        path = entry.get("path") or entry.get("name") or "?"
        kind = "dir " if entry.get("is_dir") else "file"
        size = entry.get("size")
        return f"  {kind} {path}" + (f"  ({size} bytes)" if size is not None else "")
    return f"  {entry}"


def _cmd_help(_args: list[str], _cfg: Config, _sandbox: SbxSandbox, console: Console, _thread: dict[str, str]) -> None:
    console.line(_HELP)


def _cmd_reset(_args: list[str], _cfg: Config, _sandbox: SbxSandbox, console: Console, thread: dict[str, str]) -> None:
    thread["id"] = uuid.uuid4().hex
    console.ok("Started a fresh conversation (thread reset). Sandbox is unchanged.")


def _cmd_sandbox(_args: list[str], cfg: Config, sandbox: SbxSandbox, console: Console, _thread: dict[str, str]) -> None:
    target = "cloud" if cfg.cloud else "local"
    console.line(f"  name        : {sandbox.name}")
    console.line(f"  id          : {sandbox.id}")
    console.line(f"  target      : {target} ({cfg.shape}, {cfg.cpus} vCPU / {cfg.memory})")
    console.line(f"  ttl         : {cfg.ttl}")
    console.line(f"  working dir : {sandbox.working_dir}")


def _cmd_ls(args: list[str], _cfg: Config, sandbox: SbxSandbox, console: Console, _thread: dict[str, str]) -> None:
    path = args[0] if args else sandbox.working_dir
    listing = sandbox.ls(path)
    if listing.error:
        console.error(f"ls {path}: {listing.error}")
    elif not listing.entries:
        console.dim(f"(empty) {path}")
    else:
        console.line(f"  {path}")
        for entry in listing.entries:
            console.line(_print_entry(entry))


def _cmd_read(args: list[str], _cfg: Config, sandbox: SbxSandbox, console: Console, _thread: dict[str, str]) -> None:
    if not args:
        console.warn("usage: /read <sandbox-path>")
        return
    response = sandbox.read(args[0])
    if response.error or response.file_data is None:
        console.error(f"read {args[0]}: {response.error or 'no data'}")
        return
    content = str(response.file_data["content"])
    console.rule(f"{args[0]} ({response.total_lines} lines)")
    console.write(content)
    if not content.endswith("\n"):
        console.line()


def _cmd_download(args: list[str], cfg: Config, sandbox: SbxSandbox, console: Console, _thread: dict[str, str]) -> None:
    if not args:
        console.warn("usage: /download <sandbox-path> [local-name]")
        return
    remote = args[0]
    local_name = args[1] if len(args) > 1 else Path(remote).name
    destination = Path(cfg.download_dir) / local_name
    result = sandbox.download_files([remote])[0]
    if result.error or result.content is None:
        console.error(f"download {remote}: {result.error or 'no content'}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(result.content)
    console.ok(f"Saved {len(result.content)} bytes to {destination}")


def _cmd_ttl(_args: list[str], cfg: Config, sandbox: SbxSandbox, console: Console, _thread: dict[str, str]) -> None:
    if not cfg.cloud:
        console.warn("TTL applies to cloud sandboxes only.")
        return
    ttl = sandbox.ttl()
    console.line(f"  {json.dumps(ttl, default=str) if ttl else '(no ttl reported)'}")


def _cmd_extend(args: list[str], cfg: Config, sandbox: SbxSandbox, console: Console, _thread: dict[str, str]) -> None:
    if not cfg.cloud:
        console.warn("TTL applies to cloud sandboxes only.")
    elif not args:
        console.warn("usage: /extend <duration>  (e.g. /extend 15m)")
    else:
        extended = sandbox.extend_ttl(args[0])
        console.ok(f"TTL extended: {json.dumps(extended, default=str) if extended else '(done)'}")


def _cmd_reasoning(
    args: list[str], cfg: Config, _sandbox: SbxSandbox, console: Console, _thread: dict[str, str]
) -> None:
    if not args:
        console.line(f"  reasoning display: {'on' if cfg.show_reasoning else 'off'}")
    elif args[0].lower() in {"on", "true", "1"}:
        cfg.show_reasoning = True
        console.ok("Reasoning display: on")
    elif args[0].lower() in {"off", "false", "0"}:
        cfg.show_reasoning = False
        console.ok("Reasoning display: off")
    else:
        console.warn("usage: /reasoning [on|off]")


def _cmd_clear(_args: list[str], _cfg: Config, _sandbox: SbxSandbox, console: Console, _thread: dict[str, str]) -> None:
    console.write("\033[2J\033[H" if console.color else "\n" * 40)


CommandHandler = Callable[[list[str], Config, SbxSandbox, Console, "dict[str, str]"], None]

_EXIT_COMMANDS: frozenset[str] = frozenset({"/exit", "/quit", "/q"})

_COMMANDS: dict[str, CommandHandler] = {
    "/help": _cmd_help,
    "/h": _cmd_help,
    "/?": _cmd_help,
    "/reset": _cmd_reset,
    "/new": _cmd_reset,
    "/sandbox": _cmd_sandbox,
    "/ls": _cmd_ls,
    "/read": _cmd_read,
    "/download": _cmd_download,
    "/ttl": _cmd_ttl,
    "/extend": _cmd_extend,
    "/reasoning": _cmd_reasoning,
    "/clear": _cmd_clear,
}


def handle_command(line: str, cfg: Config, sandbox: SbxSandbox, console: Console, thread: dict[str, str]) -> bool:
    """Run a slash command. Returns False to signal 'exit'."""
    parts = line.strip().split()
    command = parts[0].lower()
    if command in _EXIT_COMMANDS:
        return False
    handler = _COMMANDS.get(command)
    if handler is None:
        console.warn(f"Unknown command {command!r}. Type /help for the list.")
    else:
        handler(parts[1:], cfg, sandbox, console, thread)
    return True


# ---------------------------------------------------------------------------
# REPL
# ---------------------------------------------------------------------------


def run_turn(text: str, cfg: Config, agent: Any, console: Console, thread: dict[str, str]) -> None:
    renderer = TurnRenderer(console, show_reasoning=cfg.show_reasoning)
    config = {"configurable": {"thread_id": thread["id"]}, "recursion_limit": cfg.recursion_limit}
    try:
        for mode, payload in agent.stream(
            {"messages": [{"role": "user", "content": text}]},
            config=config,
            stream_mode=["messages", "updates"],
        ):
            renderer.handle(mode, payload)
    except GraphRecursionError:
        console.error(f"\nHit the recursion limit ({cfg.recursion_limit} steps). The turn was stopped.")
        console.dim("Raise AGENT_RECURSION_LIMIT or --recursion-limit to allow longer runs.")
    except KeyboardInterrupt:
        console.error("\nTurn interrupted.")
    finally:
        renderer.finish()


def run_repl(cfg: Config, sandbox: SbxSandbox, agent: Any, console: Console) -> None:
    thread = {"id": uuid.uuid4().hex}
    console.rule()
    console.dim("Type /help for commands. Ctrl-C or /exit to leave.")
    console.line()

    while True:
        try:
            line = input(console.paint("1;32", "you \u203a "))
        except EOFError:
            console.line()
            break
        except KeyboardInterrupt:
            console.line()
            break

        text = line.strip()
        if not text:
            continue
        if text.startswith("/"):
            if not handle_command(text, cfg, sandbox, console, thread):
                break
            continue

        console.line()
        run_turn(text, cfg, agent, console, thread)
        console.line()


# ---------------------------------------------------------------------------
# --check (offline validation, no cloud cost)
# ---------------------------------------------------------------------------


def run_checks(cfg: Config, console: Console) -> int:
    console.rule("Configuration check (no cloud sandbox is created)")
    problems = 0

    if cfg.env_files:
        console.ok(f"env files loaded: {', '.join(cfg.env_files)}")
    else:
        console.warn("No .env / .env.local found (using process env + defaults). Copy .env.example to .env.")

    console.line(f"  LLM provider : {cfg.provider}")
    console.line(f"  LLM model    : {cfg.model}")
    console.line(f"  LLM base url : {cfg.base_url}")
    effort = f" (effort={cfg.reasoning_effort})" if cfg.reasoning_effort else ""
    console.line(f"  thinking     : {cfg.thinking}{effort}")
    target = "cloud" if cfg.cloud else "local"
    console.line(f"  sandbox      : {target} shape={cfg.shape} ttl={cfg.ttl} timeout={cfg.timeout}s")

    if cfg.api_key:
        console.ok(f"API key found ({cfg.api_key[:6]}\u2026, {len(cfg.api_key)} chars)")
    else:
        keys = ", ".join(PROVIDER_KEY_ENV[cfg.provider])
        console.error(f"No API key for provider {cfg.provider!r}. Set one of {keys}.")
        problems += 1

    try:
        build_model(cfg)
        console.ok("Model constructed successfully (no network call made).")
    except Exception as exc:
        console.error(f"Model construction failed: {type(exc).__name__}: {exc}")
        problems += 1

    console.rule("Docker Sandboxes")
    if shutil.which("sbx") is None:
        console.error("'sbx' is not on PATH. Install Docker Sandboxes and run `sbx login`.")
        problems += 1
    else:
        try:
            out = subprocess.run(["sbx", "version"], capture_output=True, text=True, check=False, timeout=30)
            console.ok((out.stdout or out.stderr).strip().splitlines()[0] or "sbx present")
        except Exception as exc:
            console.warn(f"Could not run `sbx version`: {exc}")

        if cfg.cloud:
            try:
                infos = CliSbxTransport(cloud=True).list()
                console.ok(f"Cloud auth OK; {len(infos)} cloud sandbox(es) exist.")
            except SbxError as exc:
                console.warn(f"Cloud auth/list failed (run `sbx login`): {exc}")

    console.rule()
    if problems:
        console.error(f"{problems} problem(s) found.")
        return 1
    console.ok("All checks passed. Run without --check to start chatting.")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive chat playground on a Docker Cloud Sandbox, powered by a Deep Agent.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--env-file", help="Explicit env file to load (overrides .env/.env.local).")
    parser.add_argument("--check", action="store_true", help="Validate config and auth without creating a sandbox.")

    model = parser.add_argument_group("model (env: LLM_*)")
    model.add_argument("--provider", choices=sorted(PROVIDER_DEFAULTS), help="LLM provider.")
    model.add_argument("--model", help="Model name (e.g. deepseek-flash).")
    model.add_argument("--base-url", help="API base URL.")
    model.add_argument("--api-key", help="API key (prefer .env).")
    model.add_argument("--temperature", type=float, help="Sampling temperature.")
    model.add_argument("--thinking", choices=["enabled", "disabled"], help="DeepSeek thinking mode.")
    model.add_argument(
        "--reasoning-effort", choices=["low", "medium", "high", "max"], help="DeepSeek reasoning effort."
    )
    model.add_argument("--show-reasoning", action="store_true", help="Stream the model's reasoning content.")

    agent = parser.add_argument_group("agent (env: AGENT_*)")
    agent.add_argument("--system-prompt", help="Extra system prompt appended to the default.")
    agent.add_argument("--system-prompt-file", help="Read extra system prompt from a file.")
    agent.add_argument("--recursion-limit", type=int, help="Max agent steps per turn.")

    sandbox = parser.add_argument_group("sandbox (env: SBX_*)")
    sandbox.add_argument("--shape", choices=sorted(CLOUD_SHAPES), help="Billable cloud shape.")
    sandbox.add_argument("--ttl", help="Cloud TTL (e.g. 30m).")
    sandbox.add_argument("--timeout", type=int, help="Per-command timeout in seconds.")
    sandbox.add_argument("--name", help="Sandbox name.")
    sandbox.add_argument("--agent-image", dest="agent", help="sbx agent image (default: shell).")
    sandbox.add_argument("--local", action="store_true", help="Use a local microVM instead of the cloud.")
    sandbox.add_argument("--keep", action="store_true", help="Keep the sandbox on exit (still billable).")
    sandbox.add_argument("--yes", action="store_true", help="Skip the confirmation prompt.")

    ui = parser.add_argument_group("output")
    ui.add_argument("--no-color", action="store_true", help="Disable ANSI colours.")
    ui.add_argument("--download-dir", help="Where /download saves files.")

    return parser.parse_args(argv)


def print_banner(cfg: Config, console: Console) -> None:
    console.rule("Deep Agents \u00d7 Docker Cloud Sandboxes \u2014 chat playground")
    console.line(f"  model   : {cfg.model} ({cfg.provider}, thinking={cfg.thinking})")
    if cfg.cloud:
        console.line(f"  target  : cloud {cfg.shape} ({cfg.cpus} vCPU / {cfg.memory}), ttl={cfg.ttl}")
        console.warn("  cost    : BILLABLE while the sandbox exists (auto-removed on exit)")
    else:
        console.line(f"  target  : local microVM ({cfg.shape})")
    console.line(f"  workdir : {cfg.workdir}")
    console.line(f"  name    : {cfg.name}")
    console.line()


def confirm(cfg: Config, console: Console) -> bool:
    if cfg.yes:
        return True
    if not sys.stdin.isatty():
        console.error("Refusing to create a billable sandbox without a TTY. Re-run with --yes.")
        return False
    answer = input(console.paint("1;33", "  Create this sandbox and start chatting? [y/N] ")).strip().lower()
    return answer in {"y", "yes"}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    console = Console(no_color=True)  # early console; recoloured after config resolves
    try:
        env_files = load_environment(args.env_file)
        cfg = build_config(args, env_files)
    except (ValueError, OSError) as exc:
        console.error(f"Configuration error: {exc}")
        return 2

    console = Console(no_color=cfg.no_color)

    if args.check:
        return run_checks(cfg, console)

    print_banner(cfg, console)
    if not confirm(cfg, console):
        console.dim("Aborted \u2014 nothing was created.")
        return 1

    sandbox: SbxSandbox | None = None
    try:
        sandbox = create_sandbox(cfg, console)
        agent = build_agent(cfg, sandbox)
        run_repl(cfg, sandbox, agent, console)
    except KeyboardInterrupt:
        console.line()
        console.info("Interrupted.")
    except SbxError as exc:
        console.error(f"Sandbox error: {exc}")
        return 1
    except Exception as exc:  # report and still clean up
        console.error(f"Unexpected error: {type(exc).__name__}: {exc}")
        return 1
    finally:
        cleanup(sandbox, cfg, console)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
