"""Offline tests for the chat playground.

These never touch the network and never create a sandbox: everything runs
against pure helpers, in-memory fakes, and (for the loop test) an in-memory
``StateBackend`` with a scripted model.
"""

from __future__ import annotations

import io
import json
import os
from types import SimpleNamespace
from typing import Any

import pytest
from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

import chat_playground as cp

_ENV_KEYS = (
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_TEMPERATURE",
    "LLM_THINKING",
    "LLM_REASONING_EFFORT",
    "LLM_CONTEXT_WINDOW",
    "DEEPSEEK_API_KEY",
    "OPENAI_API_KEY",
    "AGENT_SYSTEM_PROMPT",
    "AGENT_RECURSION_LIMIT",
    "AGENT_SHOW_REASONING",
    "AGENT_SHOW_METRICS",
    "SBX_CLOUD",
    "SBX_SHAPE",
    "SBX_TTL",
    "SBX_TIMEOUT",
    "SBX_AGENT",
    "SBX_NAME",
    "SBX_KEEP",
    "SBX_YES",
    "NO_COLOR",
    "RENDER_MARKDOWN",
    "DOWNLOAD_DIR",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Isolate tests from the developer's shell and any real API key."""
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LLM_API_KEY", "sk-test-key")
    return monkeypatch


def make_config(**overrides: Any) -> cp.Config:
    args = cp.parse_args([])
    for key, value in overrides.items():
        setattr(args, key, value)
    return cp.build_config(args, [])


def make_console(render_markdown: bool = True) -> tuple[cp.Console, io.StringIO]:
    stream = io.StringIO()
    return cp.Console(no_color=True, stream=stream, render_markdown=render_markdown), stream


# ---------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------


def test_clip_truncates_and_notes_dropped_chars() -> None:
    assert cp._clip("abc", 10) == "abc"
    clipped = cp._clip("abcdef", 3)
    assert clipped.startswith("abc")
    assert "+3 chars" in clipped


def test_content_text_flattens_blocks() -> None:
    assert cp._content_text("hello") == "hello"
    assert cp._content_text(None) == ""
    assert cp._content_text([{"type": "text", "text": "a"}, "b", {"type": "image"}]) == "ab"


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1", True), ("true", True), ("YES", True), ("on", True), ("0", False), ("nope", False)],
)
def test_env_bool(monkeypatch: pytest.MonkeyPatch, value: str, expected: bool) -> None:
    monkeypatch.setenv("SOME_FLAG", value)
    assert cp._env_bool("SOME_FLAG", not expected) is expected


def test_env_int_and_float_fall_back_on_garbage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N", "not-a-number")
    monkeypatch.setenv("F", "also-bad")
    assert cp._env_int("N", 7) == 7
    assert cp._env_float("F") is None


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def test_defaults_target_deepseek() -> None:
    cfg = make_config()
    assert cfg.provider == "deepseek"
    assert cfg.model == "deepseek-flash"
    assert cfg.base_url == "https://api.deepseek.com"
    assert cfg.cloud is True
    assert cfg.shape == "micro"
    assert (cfg.cpus, cfg.memory) == (1, "2048m")


def test_cli_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SBX_SHAPE", "medium")
    monkeypatch.setenv("SBX_CLOUD", "false")
    cfg = make_config(shape="small", local=True)
    assert cfg.shape == "small"
    assert cfg.cloud is False


def test_api_key_falls_back_to_provider_specific_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-deepseek")
    assert make_config().api_key == "sk-from-deepseek"


def test_invalid_provider_raises() -> None:
    args = cp.parse_args([])
    args.provider = "bogus"
    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        cp.build_config(args, [])


def test_invalid_shape_raises() -> None:
    with pytest.raises(ValueError, match="Unknown SBX_SHAPE"):
        make_config(shape="gigantic")


def test_api_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValueError, match="No API key"):
        cp.build_model(make_config())


def test_resolved_system_prompt_mentions_workdir_and_extra() -> None:
    cfg = make_config(system_prompt="Be terse.")
    prompt = cfg.resolved_system_prompt()
    assert cfg.workdir in prompt
    assert prompt.rstrip().endswith("Be terse.")


def test_guess_context_window() -> None:
    assert cp.guess_context_window("deepseek-flash") == 1_000_000
    assert cp.guess_context_window("cmc/deepseek/deepseek-v4.1-flash") == 1_000_000
    assert cp.guess_context_window("deepseek-reasoner") == 128_000
    assert cp.guess_context_window("totally-unknown-model") is None


def test_context_window_from_env_and_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_CONTEXT_WINDOW", "5000")
    assert make_config().context_window == 5000
    assert make_config(context_window=1234).context_window == 1234


def test_metrics_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_SHOW_METRICS", "false")
    assert make_config().show_metrics is False
    assert make_config(no_metrics=True).show_metrics is False


def test_load_environment_prefers_local(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("PLAYGROUND_TEST_VAR=from_env\n", encoding="utf-8")
    (tmp_path / ".env.local").write_text("PLAYGROUND_TEST_VAR=from_local\n", encoding="utf-8")
    try:
        loaded = cp.load_environment()
        assert loaded == [".env", ".env.local"]
        assert os.environ["PLAYGROUND_TEST_VAR"] == "from_local"
    finally:
        os.environ.pop("PLAYGROUND_TEST_VAR", None)


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


def test_build_model_deepseek_and_openai() -> None:
    assert type(cp.build_model(make_config())).__name__ == "ThinkingChatDeepSeek"
    assert isinstance(cp.build_model(make_config(provider="openai")), ChatOpenAI)


def test_build_model_enables_stream_usage() -> None:
    # Needed so streamed responses carry usage_metadata for the metrics line.
    deepseek = cp.build_model(make_config())
    openai_model = cp.build_model(make_config(provider="openai"))
    assert isinstance(deepseek, ChatDeepSeek)
    assert isinstance(openai_model, ChatOpenAI)
    assert deepseek.stream_usage is True
    assert openai_model.stream_usage is True


def test_thinking_disabled_sets_extra_body() -> None:
    model = cp.build_model(make_config(thinking="disabled", temperature=0.3))
    assert isinstance(model, ChatDeepSeek)
    assert model.extra_body == {"thinking": {"type": "disabled"}}
    assert model.temperature == 0.3


def test_reasoning_content_is_echoed_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """DeepSeek 400s if prior reasoning_content is dropped when tools are used."""
    model = cp.build_model(make_config())
    assistant = AIMessage(
        content="On it.",
        additional_kwargs={"reasoning_content": "I should call the tool."},
        tool_calls=[{"name": "write_file", "args": {}, "id": "call_1", "type": "tool_call"}],
    )
    payload = model._get_request_payload([HumanMessage("hi"), assistant])  # type: ignore[attr-defined]
    assert payload["messages"][1]["reasoning_content"] == "I should call the tool."


# ---------------------------------------------------------------------------
# renderer
# ---------------------------------------------------------------------------


def test_renderer_streams_text_tool_call_and_result() -> None:
    console, stream = make_console()
    renderer = cp.TurnRenderer(console, show_reasoning=False)
    console.line()

    renderer.handle(
        "messages",
        (
            AIMessageChunk(content="On it. ", additional_kwargs={"reasoning_content": "hmm"}),
            {"langgraph_node": "model"},
        ),
    )
    renderer.handle(
        "updates",
        {
            "model": {
                "messages": [
                    AIMessage(content="", tool_calls=[{"name": "write_file", "args": {"file_path": "/x"}, "id": "c1"}])
                ]
            }
        },
    )
    renderer.handle("messages", (AIMessage(content="Done."), {"langgraph_node": "model"}))
    renderer.finish()

    out = stream.getvalue()
    assert "thinking" in out
    assert "assistant \u203a" in out
    assert "On it." in out
    assert "write_file" in out
    assert "/x" in out
    assert "Done." in out


def test_console_markdown_renders_heading_and_bold() -> None:
    console, stream = make_console()  # render_markdown defaults to True
    console.assistant_start()
    console.assistant_delta("# Title\n\n")
    console.assistant_delta("This is **bold** text.")
    console.assistant_end()
    out = stream.getvalue()
    assert "assistant \u203a" in out
    assert "Title" in out
    assert "bold" in out
    assert "**" not in out  # markdown markers were consumed
    assert "# Title" not in out


def test_console_markdown_disabled_streams_raw() -> None:
    console, stream = make_console(render_markdown=False)
    console.assistant_start()
    console.assistant_delta("This is **bold** text.")
    console.assistant_end()
    out = stream.getvalue()
    assert "This is **bold** text." in out


def test_console_stop_live_is_safe_without_tty() -> None:
    console, _ = make_console()
    console._stop_live()  # must not raise


def test_render_markdown_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RENDER_MARKDOWN", "false")
    assert make_config().render_markdown is False
    assert make_config(no_markdown=True).render_markdown is False


def test_renderer_shows_tool_result() -> None:
    console, stream = make_console()
    renderer = cp.TurnRenderer(console, show_reasoning=False)
    renderer.handle("messages", (AIMessage(content="run it"), {"langgraph_node": "model"}))
    renderer.handle("messages", (AIMessage(content="hello world"), {"langgraph_node": "tools"}))
    renderer.finish()
    assert "hello world" in stream.getvalue()


# ---------------------------------------------------------------------------
# metrics (throughput + context)
# ---------------------------------------------------------------------------


def test_turn_metrics_accumulate_usage_and_compute_tps() -> None:
    metrics = cp.TurnMetrics()
    metrics.add_usage(
        {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150, "output_token_details": {"reasoning": 20}}
    )
    metrics.add_usage({"input_tokens": 300, "output_tokens": 30, "total_tokens": 330})

    assert metrics.model_calls == 2
    assert metrics.input_tokens == 400  # summed billed input
    assert metrics.context_tokens == 300  # last call == current context
    assert metrics.output_tokens == 80
    assert metrics.reasoning_tokens == 20

    metrics.generation_seconds = 4.0
    assert metrics.tps == 20.0


def test_turn_metrics_tps_none_without_data() -> None:
    metrics = cp.TurnMetrics()
    assert metrics.tps is None
    metrics.output_tokens = 10
    metrics.generation_seconds = 0.0
    assert metrics.tps is None


def test_session_metrics_accumulate() -> None:
    session = cp.SessionMetrics()
    first = cp.TurnMetrics(input_tokens=100, output_tokens=20, total_tokens=120, generation_seconds=1.0)
    second = cp.TurnMetrics(input_tokens=200, output_tokens=40, total_tokens=240, generation_seconds=2.0)
    session.add(first)
    session.add(second)

    assert session.turns == 2
    assert session.input_tokens == 300
    assert session.output_tokens == 60
    assert session.tps == 20.0


def test_renderer_prints_tps_and_context() -> None:
    console, stream = make_console()
    renderer = cp.TurnRenderer(console, show_reasoning=False, show_metrics=True, context_window=1000)
    renderer.handle(
        "updates",
        {
            "model": {
                "messages": [
                    AIMessage(
                        content="hi",
                        usage_metadata={"input_tokens": 250, "output_tokens": 40, "total_tokens": 290},
                    )
                ]
            }
        },
    )
    renderer.metrics.generation_seconds = 2.0
    renderer.finish()

    out = stream.getvalue()
    assert "tok/s" in out
    assert "context 250 / 1,000" in out
    assert "25.0%" in out


def test_renderer_metrics_hidden_when_disabled() -> None:
    console, stream = make_console()
    renderer = cp.TurnRenderer(console, show_reasoning=False, show_metrics=False, context_window=1000)
    renderer.handle(
        "updates",
        {
            "model": {
                "messages": [
                    AIMessage(
                        content="hi",
                        usage_metadata={"input_tokens": 250, "output_tokens": 40, "total_tokens": 290},
                    )
                ]
            }
        },
    )
    renderer.finish()
    assert "tok/s" not in stream.getvalue()


# ---------------------------------------------------------------------------
# slash commands
# ---------------------------------------------------------------------------


class FakeSandbox:
    """Minimal stand-in for the sandbox-backed file/shell operations."""

    name = "fake-sbx"
    id = "fake-id"
    working_dir = "/home/agent/workspace"
    cloud = True

    def ls(self, path: str) -> Any:
        return SimpleNamespace(error=None, entries=[{"path": f"{path}/main.py", "is_dir": False, "size": 42}])

    def read(self, path: str) -> Any:
        return SimpleNamespace(error=None, total_lines=1, file_data={"content": "print('hi')\n"})

    def download_files(self, paths: list[str]) -> list[Any]:
        return [SimpleNamespace(error=None, content=b"downloaded")]

    def ttl(self) -> dict[str, Any]:
        return {"expires_at": "2026-01-01T00:00:00Z"}

    def extend_ttl(self, duration: str) -> dict[str, Any]:
        return {"ttl": duration}


def test_command_help_unknown_and_exit() -> None:
    console, stream = make_console()
    cfg = make_config()
    thread = {"id": "t"}
    sandbox = FakeSandbox()

    assert cp.handle_command("/help", cfg, sandbox, console, thread) is True
    assert "Commands:" in stream.getvalue()

    cp.handle_command("/nope", cfg, sandbox, console, thread)
    assert "Unknown command" in stream.getvalue()

    assert cp.handle_command("/exit", cfg, sandbox, console, thread) is False


def test_command_reset_changes_thread() -> None:
    console, _ = make_console()
    cfg = make_config()
    thread = {"id": "before"}
    cp.handle_command("/reset", cfg, FakeSandbox(), console, thread)
    assert thread["id"] != "before"


def test_command_reasoning_toggle() -> None:
    console, _ = make_console()
    cfg = make_config()
    cp.handle_command("/reasoning on", cfg, FakeSandbox(), console, {"id": "t"})
    assert cfg.show_reasoning is True
    cp.handle_command("/reasoning off", cfg, FakeSandbox(), console, {"id": "t"})
    assert cfg.show_reasoning is False


def test_command_ls_and_read() -> None:
    console, stream = make_console()
    cfg = make_config()
    sandbox = FakeSandbox()
    cp.handle_command("/ls", cfg, sandbox, console, {"id": "t"})
    cp.handle_command("/read /home/agent/workspace/main.py", cfg, sandbox, console, {"id": "t"})
    out = stream.getvalue()
    assert "main.py" in out
    assert "print('hi')" in out


def test_command_download_writes_file(tmp_path: Any) -> None:
    console, _ = make_console()
    cfg = make_config()
    cfg.download_dir = str(tmp_path)
    cp.handle_command("/download /home/agent/workspace/main.py", cfg, FakeSandbox(), console, {"id": "t"})
    saved = tmp_path / "main.py"
    assert saved.read_bytes() == b"downloaded"


def test_command_ttl_and_extend() -> None:
    console, stream = make_console()
    cfg = make_config()
    cp.handle_command("/ttl", cfg, FakeSandbox(), console, {"id": "t"})
    cp.handle_command("/extend 15m", cfg, FakeSandbox(), console, {"id": "t"})
    assert "expires_at" in stream.getvalue()
    assert "15m" in stream.getvalue()


# ---------------------------------------------------------------------------
# end-to-end turn with a scripted model + in-memory backend
# ---------------------------------------------------------------------------


class ScriptedModel(BaseChatModel):
    """Deterministic chat model that replays a fixed script."""

    script: list[Any] = Field(default_factory=list)
    index: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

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
            yield ChatGenerationChunk(message=AIMessageChunk(content="Sure, "))
            call = message.tool_calls[0]
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {"name": call["name"], "args": json.dumps(call["args"]), "id": call["id"], "index": 0}
                    ],
                )
            )
        else:
            for token in str(message.content).split(" "):
                yield ChatGenerationChunk(message=AIMessageChunk(content=token + " "))


def test_run_turn_executes_tools_and_renders() -> None:
    model = ScriptedModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"file_path": "/home/agent/workspace/demo.txt", "content": "hi"},
                        "id": "c1",
                    }
                ],
            ),
            AIMessage(content="All done."),
        ]
    )
    agent = create_deep_agent(model=model, backend=StateBackend(), system_prompt="test", checkpointer=InMemorySaver())

    console, stream = make_console()
    cfg = make_config()
    cp.run_turn("make a file", cfg, agent, console, {"id": "thread-1"})

    out = stream.getvalue()
    assert "write_file" in out
    assert "All done." in out
