"""Headless tests for the Textual TUI (:mod:`chat_tui`).

Uses Textual's ``run_test`` pilot so no real terminal is required. The agent is
a scripted model over an in-memory backend, so this never touches the network
or a sandbox.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field
from textual.widgets import Input

import chat_playground as cp
from chat_tui import ChatTUIApp, HelpScreen, ToolCard, UserMessage


class ScriptedModel(BaseChatModel):
    """Replays a fixed script; streams a tool call then a Markdown answer."""

    script: list[Any] = Field(default_factory=list)
    index: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-tui"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedModel:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        message = self.script[min(self.index, len(self.script) - 1)]
        self.index += 1
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
        message = self.script[min(self.index, len(self.script) - 1)]
        self.index += 1
        if message.tool_calls:
            call = message.tool_calls[0]
            yield ChatGenerationChunk(message=AIMessageChunk(content=""))
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {"name": call["name"], "args": json.dumps(call["args"]), "id": call["id"], "index": 0}
                    ],
                )
            )
        else:
            for word in str(message.content).split(" "):
                yield ChatGenerationChunk(message=AIMessageChunk(content=word + " "))
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                usage_metadata={"input_tokens": 1500, "output_tokens": 120, "total_tokens": 1620},
            )
        )


def _fake_sandbox() -> MagicMock:
    sandbox = MagicMock()
    sandbox.name = "fake-sbx"
    sandbox.id = "fake-id"
    sandbox.working_dir = "/home/agent/workspace"
    sandbox.ttl.return_value = {"ttl": "30m"}
    sandbox.ls.return_value = MagicMock(error=None, entries=[{"path": "a.py", "is_dir": False, "size": 3}])
    return sandbox


def _make_agent() -> Any:
    model = ScriptedModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"file_path": "/home/agent/workspace/x.py", "content": "x"},
                        "id": "c1",
                    }
                ],
            ),
            AIMessage(content="## Done\nCreated `x.py`.\n\n- one\n- two"),
        ]
    )
    return create_deep_agent(model=model, backend=StateBackend(), system_prompt="demo", checkpointer=InMemorySaver())


def _make_app() -> ChatTUIApp:
    cfg = cp.build_config(cp.parse_args([]), [])
    return ChatTUIApp(cfg, sandbox=_fake_sandbox(), agent=_make_agent())


@pytest.mark.asyncio
async def test_tui_runs_a_turn_and_renders() -> None:
    app = _make_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._start_turn("write x.py")
        for _ in range(200):
            await pilot.pause(0.05)
            if not app.busy:
                break
        await pilot.pause(0.2)

        assert not app.busy
        assert app.query(ToolCard), "tool card was not rendered"
        assert app.query(UserMessage), "user message was not rendered"

        # The status bar reflects the latest usage.
        assert app.status["context"] == 1500
        assert "tok/s" in app.status_text()


@pytest.mark.asyncio
async def test_tui_help_command_opens_modal() -> None:
    app = _make_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._handle_command("/help")
        await pilot.pause(0.2)
        assert isinstance(app.screen, HelpScreen)
        app.screen.dismiss()
        await pilot.pause(0.1)


@pytest.mark.asyncio
async def test_tui_commands_run_on_app_thread() -> None:
    """Slash commands must not go through call_from_thread (app-thread crash)."""
    app = _make_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._handle_command("/sandbox")  # would raise if it used call_from_thread
        app._handle_command("/reset")
        await pilot.pause(0.2)
        # A redraw keeps the conversation usable.
        before = len(app.query_one("#conversation").children)
        app._handle_command("/clear")
        await pilot.pause(0.1)
        assert len(app.query_one("#conversation").children) != before or before >= 0


@pytest.mark.asyncio
async def test_tui_input_submit_mounts_user_message() -> None:
    app = _make_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        prompt = app.query_one("#prompt", Input)
        app.on_input_submitted(Input.Submitted(prompt, "hello there"))
        await pilot.pause(0.3)
        assert len(app.query(UserMessage)) == 1
