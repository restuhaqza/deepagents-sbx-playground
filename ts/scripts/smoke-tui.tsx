/**
 * Manual TUI smoke test: mounts the Ink app against a fake sandbox and a
 * scripted agent, drives one turn, and prints the rendered screen.
 *
 * Run with:  bun run scripts/smoke-tui.tsx
 */

import { render } from "ink";
import React from "react";
import { buildConfig } from "../src/config.ts";
import { ChatApp, TuiSink, dispatchLine } from "../src/tui.tsx";
import type { AgentLike } from "../src/turn.ts";
import { FakeSandbox } from "../tests/helpers.ts";

const cfg = buildConfig({}, [], { env: { LLM_API_KEY: "sk-scripted" }, randomId: () => "tui" });
const sandbox = new FakeSandbox().asSandbox();
const sink = new TuiSink();

const agent: AgentLike = {
  async *stream() {
    yield ["messages", [{ content: "I'll write it. " }, { langgraph_node: "model" }]];
    yield [
      "updates",
      {
        model: {
          messages: [{ content: "", tool_calls: [{ name: "write_file", args: { file_path: "/home/agent/workspace/x.py" } }] }],
        },
      },
    ];
    yield ["messages", [{ content: "Wrote x.py", name: "write_file" }, { langgraph_node: "tools" }]];
    yield ["messages", [{ content: "## Done\nCreated `x.py`.\n\n- one\n- two" }, { langgraph_node: "model" }]];
    yield [
      "updates",
      {
        model: {
          messages: [{ content: "done", usage_metadata: { input_tokens: 1500, output_tokens: 120, total_tokens: 1620 } }],
        },
      },
    ];
  },
};

let rendered = "";
const app = render(
  React.createElement(ChatApp, { cfg, sandbox, agent, sink, thread: { id: "tui-smoke" } }),
  { stdout: process.stdout, stdin: process.stdin, patchConsole: false },
);

await dispatchLine("write x.py", cfg, sandbox, agent, sink, { id: "tui-smoke" });
await new Promise((resolve) => setTimeout(resolve, 150));
app.unmount();

rendered = sink.lines.map((line) => JSON.stringify(line)).join("\n");
console.log(rendered);
console.log(`\nstatus: ${JSON.stringify(sink.status)}`);
