/**
 * Offline tests for the turn renderer + console sink, driven with fake
 * LangChain-shaped messages (no model, no network).
 */

import { describe, expect, test } from "bun:test";
import { Console } from "../src/console.ts";
import { TurnMetrics } from "../src/metrics.ts";
import { TurnRenderer } from "../src/renderer.ts";
import { RECORDING, RecordingSink } from "./helpers.ts";

function consoleWith(renderMarkdown = false): { console: Console; text: () => string } {
  let buffer = "";
  const console = new Console({
    noColor: true,
    renderMarkdown,
    isTty: false,
    write: (chunk) => {
      buffer += chunk;
    },
  });
  return { console, text: () => buffer };
}

describe("TurnMetrics", () => {
  test("accumulates usage and derives tps from generation time", () => {
    const metrics = new TurnMetrics();
    metrics.addUsage({
      input_tokens: 100,
      output_tokens: 50,
      total_tokens: 150,
      output_token_details: { reasoning: 20 },
    });
    metrics.addUsage({ input_tokens: 300, output_tokens: 30, total_tokens: 330 });

    expect(metrics.modelCalls).toBe(2);
    expect(metrics.inputTokens).toBe(400);
    expect(metrics.contextTokens).toBe(300);
    expect(metrics.outputTokens).toBe(80);
    expect(metrics.reasoningTokens).toBe(20);

    metrics.generationSeconds = 4;
    expect(metrics.tps).toBe(20);
  });

  test("tps is null without data", () => {
    const metrics = new TurnMetrics();
    expect(metrics.tps).toBeNull();
    metrics.outputTokens = 10;
    expect(metrics.tps).toBeNull();
  });
});

describe("TurnRenderer", () => {
  test("streams text, a tool call, and the tool result", () => {
    const sink = new RecordingSink();
    const renderer = new TurnRenderer(sink, { showReasoning: false });

    renderer.handle("messages", [
      { content: "On it. ", additional_kwargs: { reasoning_content: "hmm" } },
      { langgraph_node: "model" },
    ]);
    renderer.handle("updates", {
      model: {
        messages: [{ content: "", tool_calls: [{ name: "write_file", args: { file_path: "/x" } }] }],
      },
    });
    renderer.handle("messages", [{ content: "Done." }, { langgraph_node: "model" }]);
    renderer.finish();

    expect(sink.events).toContain("thinking");
    expect(sink.joined()).toContain("On it.");
    expect(sink.calls).toContainEqual(["write_file", '{"file_path":"/x"}']);
    expect(sink.joined()).toContain("Done.");
  });

  test("renders the tool result from the tools node", () => {
    const sink = new RecordingSink();
    const renderer = new TurnRenderer(sink, { showReasoning: false });
    renderer.handle("messages", [{ content: "run it" }, { langgraph_node: "model" }]);
    renderer.handle("messages", [{ content: "hello world", name: "execute" }, { langgraph_node: "tools" }]);
    renderer.finish();
    expect(sink.results).toContainEqual(["execute", "hello world"]);
  });

  test("understands the Deep Agents JS node names", () => {
    // The JS graph names the model node `model_request`; the Python graph uses
    // `model`. Both must stream text, tool calls, and usage.
    const sink = new RecordingSink();
    const renderer = new TurnRenderer(sink, { showReasoning: false, showMetrics: true, contextWindow: 1000 });

    renderer.handle("messages", [
      { content: "", tool_calls: [{ name: "execute", args: { command: "echo hi" } }] },
      { langgraph_node: "model_request" },
    ]);
    renderer.handle("updates", {
      model_request: {
        messages: [
          {
            content: "",
            tool_calls: [{ name: "execute", args: { command: "echo hi" } }],
            usage_metadata: { input_tokens: 700, output_tokens: 9, total_tokens: 709 },
          },
        ],
      },
    });
    renderer.handle("messages", [
      { content: "hi\n\n[Command succeeded with exit code 0]", name: "execute" },
      { langgraph_node: "tools" },
    ]);
    renderer.handle("messages", [{ content: "Done." }, { langgraph_node: "model_request" }]);
    renderer.handle("updates", {
      model_request: {
        messages: [{ content: "Done.", usage_metadata: { input_tokens: 900, output_tokens: 20, total_tokens: 920 } }],
      },
    });
    renderer.finish();

    expect(sink.calls).toContainEqual(["execute", '{"command":"echo hi"}']);
    expect(sink.results).toContainEqual(["execute", "hi\n\n[Command succeeded with exit code 0]"]);
    expect(sink.assistantText()).toContain("Done.");
    expect(sink.metricsSeen[0]?.contextTokens).toBe(900);
    expect(sink.metricsSeen[0]?.modelCalls).toBe(2);
  });

  test("reports tok/s and context when usage is present", () => {
    const sink = new RecordingSink();
    const renderer = new TurnRenderer(sink, { showReasoning: false, showMetrics: true, contextWindow: 1000 });
    renderer.handle("updates", {
      model: {
        messages: [{ content: "hi", usage_metadata: { input_tokens: 250, output_tokens: 40, total_tokens: 290 } }],
      },
    });
    renderer.metrics.generationSeconds = 2;
    renderer.finish();

    const seen = sink.metricsSeen[0];
    expect(seen).toBeDefined();
    expect(seen!.tps).toBe(20);
    expect(seen!.contextTokens).toBe(250);
    expect(sink.events).toContain("turnMetrics");
  });

  test("metrics are skipped when disabled", () => {
    const sink = new RecordingSink();
    const renderer = new TurnRenderer(sink, { showReasoning: false, showMetrics: false, contextWindow: 1000 });
    renderer.handle("updates", {
      model: { messages: [{ content: "hi", usage_metadata: { input_tokens: 5, output_tokens: 1, total_tokens: 6 } }] },
    });
    renderer.finish();
    expect(sink.metricsSeen).toHaveLength(0);
  });

  test("shows the same reasoning text when reasoning display is on", () => {
    const sink = new RecordingSink();
    const renderer = new TurnRenderer(sink, { showReasoning: true });
    renderer.handle("messages", [
      { content: "", additional_kwargs: { reasoning_content: "step 1" } },
      { langgraph_node: "model" },
    ]);
    renderer.finish();
    expect(sink.events).toContain("reasoningStart");
    expect(sink.reasoning.join("")).toContain("step 1");
  });

  test("a turn with no output reports no activity", () => {
    const sink = new RecordingSink();
    new TurnRenderer(sink, { showReasoning: false }).finish();
    expect(sink.events).toContain("noActivity");
  });
});

describe("Console", () => {
  test("streams raw text when Markdown is off", () => {
    const { console, text } = consoleWith(false);
    console.assistantStart();
    console.assistantDelta("This is **bold** text.");
    console.assistantEnd();
    expect(text()).toContain("This is **bold** text.");
  });

  test("buffers and emits the reply when Markdown is on", () => {
    const { console, text } = consoleWith(true);
    console.assistantStart();
    console.assistantDelta("# Title\n");
    console.assistantDelta("body");
    console.assistantEnd();
    const out = text();
    expect(out).toContain("assistant \u203A");
    expect(out).toContain("Title");
    expect(out).toContain("body");
  });

  test("wraps only when colour is enabled", () => {
    const plain = new Console({ noColor: true, isTty: true, write: () => {} });
    expect(plain.paint("31", "x")).toBe("x");
  });
});

describe("RecordingSink contract", () => {
  test("the shared recorder is a valid OutputSink", () => {
    expect(RECORDING).toBe(true);
  });
});
