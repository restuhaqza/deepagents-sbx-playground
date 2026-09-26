/**
 * Offline tests for the slash commands, a scripted end-to-end turn, and the TUI
 * sink/dispatcher — all without a sandbox, a network call, or a real terminal.
 */

import { describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { handleCommand, type Thread } from "../src/commands.ts";
import { buildConfig } from "../src/config.ts";
import { dispatchLine, TuiSink } from "../src/tui.tsx";
import { type AgentLike, runTurn } from "../src/turn.ts";
import { FakeSandbox, RecordingSink } from "./helpers.ts";

const cfg = () => buildConfig({}, [], { env: { LLM_API_KEY: "sk-test-key" }, randomId: () => "testid" });

function thread(id = "t"): Thread {
  return { id };
}

/** An agent stream that always throws, for the error-path tests. */
function failingStream(error: Error): AsyncIterable<[string, unknown]> {
  return {
    [Symbol.asyncIterator]() {
      return {
        next() {
          return Promise.reject(error);
        },
      };
    },
  };
}

describe("slash commands", () => {
  test("help, unknown, and exit", async () => {
    const sink = new RecordingSink();
    const sandbox = new FakeSandbox().asSandbox();
    expect(await handleCommand("/help", cfg(), sandbox, sink, thread())).toBe(true);
    expect(sink.joined()).toContain("Commands:");

    await handleCommand("/nope", cfg(), sandbox, sink, thread());
    expect(sink.joined()).toContain("Unknown command");

    expect(await handleCommand("/exit", cfg(), sandbox, sink, thread())).toBe(false);
  });

  test("/reset starts a new thread", async () => {
    const sink = new RecordingSink();
    const target = thread("before");
    await handleCommand("/reset", cfg(), new FakeSandbox().asSandbox(), sink, target);
    expect(target.id).not.toBe("before");
  });

  test("/reasoning toggles the flag", async () => {
    const sink = new RecordingSink();
    const sandbox = new FakeSandbox().asSandbox();
    const config = cfg();
    await handleCommand("/reasoning on", config, sandbox, sink, thread());
    expect(config.showReasoning).toBe(true);
    await handleCommand("/reasoning off", config, sandbox, sink, thread());
    expect(config.showReasoning).toBe(false);
  });

  test("/ls and /read report sandbox contents", async () => {
    const sink = new RecordingSink();
    const sandbox = new FakeSandbox().asSandbox();
    await handleCommand("/ls", cfg(), sandbox, sink, thread());
    await handleCommand("/read /home/agent/workspace/main.py", cfg(), sandbox, sink, thread());
    expect(sink.joined()).toContain("main.py");
    expect(sink.joined()).toContain("print('hi')");
  });

  test("/download writes the file locally", async () => {
    const sink = new RecordingSink();
    const dir = mkdtempSync(join(tmpdir(), "ts-download-"));
    const config = cfg();
    config.downloadDir = dir;
    await handleCommand(
      "/download /home/agent/workspace/main.py",
      config,
      new FakeSandbox().asSandbox(),
      sink,
      thread(),
    );
    expect(readFileSync(join(dir, "main.py"), "utf8")).toBe("downloaded");
  });

  test("/ttl and /extend report the sandbox TTL", async () => {
    const sink = new RecordingSink();
    const sandbox = new FakeSandbox().asSandbox();
    await handleCommand("/ttl", cfg(), sandbox, sink, thread());
    await handleCommand("/extend 15m", cfg(), sandbox, sink, thread());
    expect(sink.joined()).toContain("expires_at");
    expect(sink.joined()).toContain("15m");
  });

  test("TTL commands warn on local sandboxes", async () => {
    const sink = new RecordingSink();
    const config = buildConfig({ local: true }, [], { env: { LLM_API_KEY: "sk" } });
    await handleCommand("/ttl", config, new FakeSandbox().asSandbox(), sink, thread());
    expect(sink.notices.some(([kind, text]) => kind === "warn" && text.includes("cloud sandboxes only"))).toBe(true);
  });
});

describe("end-to-end turn", () => {
  function scriptedAgent(): AgentLike {
    const script: Array<[string, unknown]> = [
      [
        "messages",
        [{ content: "Sure, ", additional_kwargs: { reasoning_content: "plan" } }, { langgraph_node: "model" }],
      ],
      [
        "updates",
        { model: { messages: [{ content: "", tool_calls: [{ name: "write_file", args: { file_path: "/x" } }] }] } },
      ],
      ["messages", [{ content: "", name: "write_file" }, { langgraph_node: "tools" }]],
      ["messages", [{ content: "All done." }, { langgraph_node: "model" }]],
      [
        "updates",
        {
          model: {
            messages: [
              { content: "All done.", usage_metadata: { input_tokens: 120, output_tokens: 12, total_tokens: 132 } },
            ],
          },
        },
      ],
    ];
    return {
      async *stream() {
        for (const entry of script) yield entry;
      },
    };
  }

  test("runTurn streams tools, text, and metrics", async () => {
    const sink = new RecordingSink();
    const metrics = await runTurn("make a file", cfg(), scriptedAgent(), sink, thread("thread-1"));

    expect(sink.calls).toContainEqual(["write_file", '{"file_path":"/x"}']);
    expect(sink.assistantText()).toContain("All done.");
    expect(metrics.contextTokens).toBe(120);
    expect(sink.events).toContain("turnMetrics");
  });

  test("a failing agent is reported and still returns metrics", async () => {
    const sink = new RecordingSink();
    const failing: AgentLike = {
      stream() {
        return failingStream(new Error("boom"));
      },
    };
    await runTurn("x", cfg(), failing, sink, thread());
    expect(sink.notices.some(([kind, text]) => kind === "error" && text.includes("boom"))).toBe(true);
  });

  test("the recursion-limit message is friendly", async () => {
    const sink = new RecordingSink();
    const failing: AgentLike = {
      stream() {
        const error = new Error("Recursion limit of 60 reached");
        error.name = "GraphRecursionError";
        return failingStream(error);
      },
    };
    await runTurn("x", cfg(), failing, sink, thread());
    expect(sink.notices.some(([, text]) => text.includes("recursion limit"))).toBe(true);
  });
});

describe("TUI sink and dispatcher", () => {
  test("an assistant turn produces user, assistant, tool, and metric lines", async () => {
    const sink = new TuiSink();
    const agent: AgentLike = {
      async *stream() {
        yield ["messages", [{ content: "hi" }, { langgraph_node: "model" }]];
        yield [
          "updates",
          {
            model: {
              messages: [{ content: "hi", usage_metadata: { input_tokens: 10, output_tokens: 2, total_tokens: 12 } }],
            },
          },
        ];
      },
    };
    const keep = await dispatchLine("hello", cfg(), new FakeSandbox().asSandbox(), agent, sink, thread());
    expect(keep).toBe(true);
    expect(sink.lines[0]).toMatchObject({ kind: "user", text: "hello" });
    expect(sink.lines.some((line) => line.kind === "assistant")).toBe(true);
    expect(sink.lines.some((line) => line.kind === "metrics" && line.text.includes("tok/s"))).toBe(true);
    expect(sink.status.context).toBe(10);
    expect(sink.busy).toBe(false);
  });

  test("slash commands are dispatched through the sink", async () => {
    const sink = new TuiSink();
    const agent: AgentLike = {
      async *stream() {},
    };
    const keep = await dispatchLine("/help", cfg(), new FakeSandbox().asSandbox(), agent, sink, thread());
    expect(keep).toBe(true);
    expect(sink.lines.some((line) => line.kind === "notice" && line.text.includes("Commands:"))).toBe(true);

    expect(await dispatchLine("/exit", cfg(), new FakeSandbox().asSandbox(), agent, sink, thread())).toBe(false);
  });

  test("blank input is a no-op", async () => {
    const sink = new TuiSink();
    const agent: AgentLike = {
      async *stream() {},
    };
    expect(await dispatchLine("   ", cfg(), new FakeSandbox().asSandbox(), agent, sink, thread())).toBe(true);
    expect(sink.lines).toHaveLength(0);
  });
});
