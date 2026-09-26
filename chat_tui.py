#!/usr/bin/env python3
"""Full-screen Textual TUI for the deepagents-sbx chat playground.

Launched by ``chat_playground.py`` (``run_tui``) when stdout is a TTY. It shares
:class:`chat_playground.TurnRenderer` and the slash commands through the
:class:`~chat_playground.OutputSink` interface, so the agent loop is identical to
the inline REPL -- only the presentation differs.

Layout
------

* a scrollable **conversation** pane: user prompts, streaming Markdown answers,
  and collapsible tool-call cards;
* a **status bar** with model/sandbox/TTL, plus live tok/s and context usage;
* an **input** box; ``/help`` opens the command reference.

The pattern: the agent runs in a Textual *thread worker* (Textual requires
widgets to be touched only from the app's own thread). Worker callbacks marshal
every UI mutation back via this app's ``call_from_thread``.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:  # pragma: no cover - import only for typing
    from chat_playground import Config, SessionMetrics, TurnMetrics

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Collapsible, Footer, Input, Markdown, Static
from textual.worker import Worker

from chat_playground import (
    _HELP,
    SessionMetrics,
    handle_command,
    run_turn,
)

_STREAM_FLUSH_SECONDS: float = 0.1
"""Throttle for live Markdown updates in the TUI (~10 fps max)."""

_ART: str = r"""
 ___  ___  ___  _  _  ___  _  _  ___  _  _  ___  ___
(  _)(  _)(  ,)( \( )(  _)( \( )(_  )(_ \( ) __)(  ,)
 )(_) )_)( (__) )  (  )__) )  (  / /_  )  (( (_-. )  \
(___) (__)(___)(_)\_)(__)  (_)\_)(___)(_)\_)(___)(_)\_)
"""

_ART = ""
"""Reserved for a splash banner; kept empty to avoid ASCII-art noise."""


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------


class UserMessage(Static):
    """A right-aligned user prompt."""

    def __init__(self, text: str) -> None:
        super().__init__(text, classes="user-message")


class AssistantMessage(Static):
    """A streaming Markdown bubble for one assistant answer."""

    def __init__(self) -> None:
        super().__init__(classes="assistant-message")
        self._md: Markdown | None = None
        self.markdown_text = ""

    def compose(self) -> ComposeResult:
        yield Static("assistant \u203a", classes="message-label")
        self._md = Markdown("")
        yield self._md

    def set_markdown(self, text: str) -> None:
        """Replace the rendered Markdown (used for live streaming updates)."""
        self.markdown_text = text

    def close(self) -> None:
        """Push the buffered Markdown into the widget (idempotent)."""
        if self._md is not None and self.markdown_text:
            self._md.update(self.markdown_text)


class SystemNotice(Static):
    """Dimmed system/status text."""

    def __init__(self, text: str, *, variant: str = "") -> None:
        super().__init__(text, classes=f"notice {variant}".strip())


class ToolCard(Collapsible):
    """A collapsible tool call + its result."""

    def __init__(self, name: str) -> None:
        super().__init__(title=f"\u2699 {name}", collapsed=False, classes="tool-card")
        self.result_text: str | None = None
        self._body: Static | None = None
        self._args = ""

    def compose(self) -> ComposeResult:
        self._body = Static("", classes="tool-body")
        yield self._body

    def set_args(self, args: str) -> None:
        self._args = args
        self._render_body()

    def set_result(self, name: str | None, text: str) -> None:
        self.result_text = text
        self._render_body()

    def _render_body(self) -> None:
        if self._body is None:
            return
        lines = [self._args]
        if self.result_text is not None:
            lines.append(f"\u21b3 {self.result_text}")
        self._body.update("\n".join(line for line in lines if line))


class StatusBar(Static):
    """Bottom status line: model, sandbox, and live metrics."""

    def on_mount(self) -> None:
        self.set_interval(1.0, self.refresh_status)

    def refresh_status(self) -> None:
        app = self.app
        if isinstance(app, ChatTUIApp):
            self.update(app.status_text())


class HelpScreen(ModalScreen[None]):
    """Modal command reference."""

    BINDINGS: ClassVar[list[Binding]] = [Binding("escape,q,?,f1", "dismiss", "close")]  # type: ignore[assignment]

    def compose(self) -> ComposeResult:
        with Vertical(id="help-box"):
            yield Static("Help", id="help-title")
            yield Static(_HELP, id="help-body")
            yield Static("esc / q to close", id="help-hint")


# ---------------------------------------------------------------------------
# Bridge between the worker thread and the UI
# ---------------------------------------------------------------------------


@dataclass
class UIState:
    """Mutable shared state (only the app thread touches widget-bound fields)."""

    pending_live: str = ""
    last_flush: float = 0.0
    assistant: AssistantMessage | None = None
    assistant_opened: bool = False
    pending_tool_args: dict[str, list[tuple[str, str]]] = field(default_factory=dict)


class WorkerSink:
    """A :class:`chat_playground.OutputSink` that marshals mutations to the app.

    The agent runs on a Textual *thread* worker, but slash commands run on the
    app thread itself. ``call_from_thread`` is illegal from the app thread, so
    the marshal target is injected: the worker sink uses ``call_from_thread``,
    while the command sink calls the app methods directly.
    """

    def __init__(self, marshaller: Callable[..., Any], target: Any) -> None:
        self._marshaller = marshaller
        self._target = target

    @classmethod
    def for_worker(cls, app: ChatTUIApp) -> WorkerSink:
        return cls(app.call_from_thread, app)

    @classmethod
    def for_app(cls, app: ChatTUIApp) -> WorkerSink:
        return cls(lambda method, *args: method(*args), app)

    # -- marshalling helper ----------------------------------------------

    def _call(self, method: str, *args: Any) -> None:
        self._marshaller(getattr(self._target, method), *args)

    # -- OutputSink -------------------------------------------------------

    def assistant_start(self) -> None:
        self._call("ui_assistant_start")

    def assistant_delta(self, text: str) -> None:
        self._call("ui_assistant_delta", text)

    def assistant_end(self) -> None:
        self._call("ui_assistant_end")

    def reasoning_start(self) -> None:
        self._call("ui_reasoning_start")

    def reasoning_delta(self, text: str) -> None:
        self._call("ui_reasoning_delta", text)

    def reasoning_end(self) -> None:
        self._call("ui_reasoning_end")

    def thinking(self) -> None:
        self._call("ui_thinking")

    def tool_call(self, name: str, args: str) -> None:
        self._call("ui_tool_call", name, args)

    def tool_result(self, name: str | None, text: str) -> None:
        self._call("ui_tool_result", name, text)

    def turn_metrics(self, metrics: TurnMetrics, context_window: int | None) -> None:
        self._call("ui_turn_metrics", metrics, context_window)

    def session_metrics(self, session: SessionMetrics) -> None:
        self._call("ui_session_metrics", session)

    def no_activity(self) -> None:
        self._call("ui_notice", "dim", "(the agent produced no visible output)")

    def notice(self, kind: str, text: str) -> None:
        self._call("ui_notice", kind, text)

    def rule(self, title: str = "") -> None:
        self._call("ui_notice", "dim", f"\u2500\u2500 {title}" if title else "\u2500" * 24)

    def clear(self) -> None:
        self._call("ui_notice", "dim", "(conversation kept; press ctrl+l to redraw)")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


class ChatTUIApp(App[None]):
    """The full-screen chat playground."""

    CSS = """
    Screen { layout: vertical; }
    #conversation { height: 1fr; padding: 0 1; scrollbar-size-vertical: 2; }
    #status { height: 1; background: $boost; color: $text-muted; padding: 0 1; }
    #prompt { dock: bottom; height: 3; }
    UserMessage { text-align: right; color: $text; padding: 0 1; margin: 1 0 0 0; }
    AssistantMessage { margin: 0 0 1 0; }
    .message-label { color: $accent; text-style: bold; }
    .notice { color: $text-muted; }
    .notice.error { color: $error; }
    .notice.ok { color: $success; }
    .notice.warn { color: $warning; }
    ToolCard { margin: 0 0 1 0; border: none; }
    ToolCard > .collapsible--title { color: $secondary; }
    .tool-body { color: $text-muted; padding: 0 0 0 2; }
    #help-box { background: $surface; border: round $accent; padding: 1 2; width: 90%; height: auto; max-height: 90%; }
    #help-title { text-style: bold; color: $accent; }
    #help-body { height: auto; }
    #help-hint { color: $text-muted; }
    """

    BINDINGS: ClassVar[list[Binding]] = [  # type: ignore[assignment]
        Binding("ctrl+c", "quit_app", "quit"),
        Binding("ctrl+j", "noop", "newline", show=False),
        Binding("f1,question_mark", "help", "help"),
        Binding("ctrl+l", "redraw", "redraw"),
        Binding("ctrl+t", "toggle_ttl", "ttl", show=False),
    ]

    def __init__(self, cfg: Config, sandbox: Any, agent: Any) -> None:
        super().__init__()
        self.cfg = cfg
        self.sandbox = sandbox
        self.agent = agent
        self.thread = {"id": uuid.uuid4().hex}
        self.session = SessionMetrics()
        self.status: dict[str, float | int | None] = {"tps": None, "context": None}
        self.state = UIState()
        self.busy = False

    # -- layout -----------------------------------------------------------

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="conversation"):
            yield SystemNotice("Deep Agents \u00d7 Docker Cloud Sandboxes")
            yield SystemNotice(f"model: {self.cfg.model} \u00b7 sandbox: {self.sandbox.name}")
            yield SystemNotice("Type a request, or /help for commands. Click a tool card to expand it; ctrl+c to quit.")
        yield Input(placeholder="Ask the agent to write, run, or edit code in the sandbox\u2026", id="prompt")
        yield StatusBar(id="status")
        yield Footer()

    def on_mount(self) -> None:
        self.title = "deepagents-sbx chat"
        self.sub_title = self.cfg.model
        self.query_one("#prompt", Input).focus()
        self._refresh_status()

    # -- helpers ----------------------------------------------------------

    def _scroll_end(self) -> None:
        self.query_one("#conversation", VerticalScroll).scroll_end(animate=False)

    def _write(self, widget: Any) -> None:
        self.query_one("#conversation", VerticalScroll).mount(widget)
        self._scroll_end()

    def status_text(self) -> str:
        sandbox = "cloud" if self.cfg.cloud else "local"
        ttl = f" \u00b7 ttl {self.cfg.ttl}" if self.cfg.cloud else ""
        tps = f"{self.status['tps']:.0f} tok/s" if self.status.get("tps") else "-- tok/s"
        context = self.status.get("context")
        if context is not None and self.cfg.context_window:
            pct = context / self.cfg.context_window * 100
            ctx = f"ctx {context:,} tok ({pct:.2f}%)"
        elif context is not None:
            ctx = f"ctx {context:,} tok"
        else:
            ctx = "ctx --"
        busy = " \u00b7 running\u2026" if self.busy else ""
        return f" {self.cfg.model} \u00b7 {sandbox}:{self.sandbox.name}{ttl} \u00b7 {tps} \u00b7 {ctx}{busy} "

    def _refresh_status(self) -> None:
        self.query_one("#status", StatusBar).update(self.status_text())

    # -- UI mutation API (app thread only) --------------------------------

    def ui_assistant_start(self) -> None:
        assistant = AssistantMessage()
        self.state.assistant = assistant
        self.state.assistant_opened = True
        self.state.pending_live = ""
        self.state.last_flush = 0.0
        self._write(assistant)

    def ui_assistant_delta(self, text: str) -> None:
        self.state.pending_live += text
        now = time.monotonic()
        if now - self.state.last_flush >= _STREAM_FLUSH_SECONDS and self.state.assistant is not None:
            self.state.last_flush = now
            self.state.assistant.set_markdown(self.state.pending_live)
            self.state.assistant.close()
            self._scroll_end()

    def ui_assistant_end(self) -> None:
        assistant = self.state.assistant
        if assistant is not None:
            assistant.set_markdown(self.state.pending_live)
            assistant.close()
        self.state.assistant = None
        self.state.assistant_opened = False
        self._scroll_end()

    def ui_reasoning_start(self) -> None:
        self._write(SystemNotice("\U0001f9e0 reasoning\u2026"))

    def ui_reasoning_delta(self, text: str) -> None:
        self._write(SystemNotice(f"\U0001f9e0 {text}"))

    def ui_reasoning_end(self) -> None:
        pass

    def ui_thinking(self) -> None:
        self._write(SystemNotice("\U0001f9e0 thinking\u2026"))

    def ui_tool_call(self, name: str, args: str) -> None:
        card = ToolCard(name)
        self.state.pending_tool_args.setdefault(name, []).append((name, args))
        self._write(card)
        card.set_args(args)
        self._scroll_end()

    def ui_tool_result(self, name: str | None, text: str) -> None:
        pending = self.state.pending_tool_args.get(name or "", [])
        for card in reversed(self.query(ToolCard)):
            if card.result_text is None and (name is None or card.title.endswith(name or "")):
                card.set_result(name, text)
                if pending:
                    pending.pop()
                self._scroll_end()
                return
        # Fallback: no open card matched.
        self._write(SystemNotice(f"\u21b3 {text}"))

    def ui_turn_metrics(self, metrics: TurnMetrics, context_window: int | None) -> None:
        if metrics.tps:
            self.status["tps"] = metrics.tps
        if metrics.context_tokens is not None:
            self.status["context"] = metrics.context_tokens
        if self.cfg.show_metrics and metrics.model_calls:
            speed = f"{metrics.tps:.1f} tok/s" if metrics.tps else "n/a"
            out = f"out {metrics.output_tokens:,}"
            if metrics.reasoning_tokens:
                out += f" (reasoning {metrics.reasoning_tokens:,})"
            self._write(SystemNotice(f"\u23f1  {speed} \u00b7 {out} in {metrics.generation_seconds:.1f}s"))
        self._refresh_status()

    def ui_session_metrics(self, session: SessionMetrics) -> None:
        self._refresh_status()

    def ui_notice(self, kind: str, text: str) -> None:
        self._write(SystemNotice(text, variant=kind))

    # -- event handling ---------------------------------------------------

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return
        if text.startswith("/"):
            self._handle_command(text)
            return
        self._start_turn(text)

    def _handle_command(self, text: str) -> None:
        command = text.split(maxsplit=1)[0].lower()
        if command in {"/quit", "/exit", "/q"}:
            self.exit()
            return
        if command == "/clear":
            self.action_redraw()
            return
        if command in {"/help", "/h", "/?"}:
            self.action_help()
            return
        sink = WorkerSink.for_app(self)
        handle_command(text, self.cfg, self.sandbox, sink, self.thread)

    def _start_turn(self, text: str) -> None:
        self._write(UserMessage(text))
        self.busy = True
        self._refresh_status()
        self.query_one("#prompt", Input).disabled = True
        self._run_turn(text)

    @work(thread=True, exclusive=True, exit_on_error=False)
    def _run_turn(self, text: str) -> None:
        sink = WorkerSink.for_worker(self)
        try:
            metrics = run_turn(text, self.cfg, self.agent, sink, self.thread)
        except Exception as exc:
            self.call_from_thread(self.ui_notice, "error", f"error: {type(exc).__name__}: {exc}")
            self.call_from_thread(self._turn_finished)
            return
        # Keep session totals in the app thread to avoid cross-thread mutation.
        self.call_from_thread(self._record_session, metrics)

    def _record_session(self, metrics: TurnMetrics) -> None:
        self.session.add(metrics)
        if self.cfg.show_metrics:
            self.ui_session_metrics(self.session)
        self._turn_finished()

    def _turn_finished(self) -> None:
        self.busy = False
        prompt = self.query_one("#prompt", Input)
        prompt.disabled = False
        prompt.focus()
        self._refresh_status()
        self.bell()

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        if event.worker.is_finished and self.busy:
            self._turn_finished()

    # -- actions ----------------------------------------------------------

    def action_quit_app(self) -> None:
        self.exit()

    def action_noop(self) -> None:
        pass

    def action_help(self) -> None:
        self.push_screen(HelpScreen())

    def action_redraw(self) -> None:
        self.query_one("#conversation", VerticalScroll).remove_children()
        self._write(SystemNotice("Deep Agents \u00d7 Docker Cloud Sandboxes"))
        self._write(SystemNotice(f"model: {self.cfg.model} \u00b7 sandbox: {self.sandbox.name}"))

    def action_toggle_ttl(self) -> None:
        if not self.cfg.cloud:
            self.ui_notice("warn", "TTL applies to cloud sandboxes only.")
            return
        ttl = self.sandbox.ttl()
        self.ui_notice("dim", f"ttl: {ttl}")


def run_tui(cfg: Config, sandbox: Any, agent: Any) -> None:
    """Entry point used by ``chat_playground.main``."""
    ChatTUIApp(cfg, sandbox, agent).run()


__all__ = ["ChatTUIApp", "run_tui"]
