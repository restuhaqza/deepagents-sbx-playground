/**
 * Streams one agent turn to an `OutputSink`: assistant text (with reasoning and
 * tool calls), then the token/timing metrics.
 *
 * LangGraph's `messages` stream yields `[chunk, metadata]` tuples and `updates`
 * yields `{node: {messages: [...]}}`. Assistant chunks are timed, tool results
 * end the generation clock, and usage on the final model message becomes the
 * metrics — exactly the behaviour of the Python `TurnRenderer`.
 */

import { clip, contentText } from "./clip.ts";
import { TurnMetrics, type UsageLike } from "./metrics.ts";
import type { OutputSink } from "./sink.ts";

export interface RendererOptions {
  showReasoning: boolean;
  showMetrics?: boolean;
  contextWindow?: number;
  maxArgs?: number;
  maxResult?: number;
}

/** A LangChain message with the loose fields the renderer inspects. */
interface LooseMessage {
  content?: unknown;
  name?: string | null;
  additional_kwargs?: Record<string, unknown> | null;
  usage_metadata?: UsageLike | null;
  tool_calls?: Array<{ name?: string; args?: unknown }> | null;
}

/**
 * LangGraph node names whose output is a model generation.
 *
 * `model_request` is what Deep Agents JS emits; `model` is the Python graph's
 * name and is kept so the renderer works against either.
 */
const MODEL_NODES = new Set(["model", "model_request"]);

/** The node carrying tool results in both graphs. */
const TOOL_NODE = "tools";

export class TurnRenderer {
  readonly metrics = new TurnMetrics();
  private readonly sink: OutputSink;
  private readonly showReasoning: boolean;
  private readonly showMetrics: boolean;
  private readonly contextWindow: number | undefined;
  private readonly maxArgs: number;
  private readonly maxResult: number;

  private textOpen = false;
  private reasoningOpen = false;
  private thinkingAnnounced = false;
  private sawActivity = false;

  constructor(sink: OutputSink, options: RendererOptions) {
    this.sink = sink;
    this.showReasoning = options.showReasoning;
    this.showMetrics = options.showMetrics ?? true;
    this.contextWindow = options.contextWindow;
    this.maxArgs = options.maxArgs ?? 600;
    this.maxResult = options.maxResult ?? 1400;
  }

  /** Handle one `streamMode` event pair. */
  handle(mode: string, payload: unknown): void {
    if (mode === "messages") {
      const [message, metadata] = Array.isArray(payload)
        ? (payload as [LooseMessage, { langgraph_node?: string }])
        : [undefined, undefined];
      this.handleMessage(message, metadata);
    } else if (mode === "updates") {
      this.handleUpdate(payload);
    }
  }

  private closeText(): void {
    if (this.textOpen) {
      this.sink.assistantEnd();
      this.textOpen = false;
    }
  }

  private closeReasoning(): void {
    if (this.reasoningOpen) {
      this.sink.reasoningEnd();
      this.reasoningOpen = false;
    }
  }

  private openText(): void {
    this.closeReasoning();
    if (!this.textOpen) {
      this.sink.assistantStart();
      this.textOpen = true;
    }
  }

  private handleMessage(message: LooseMessage | undefined, metadata: { langgraph_node?: string } | undefined): void {
    if (!message) return;
    const node = metadata?.langgraph_node;
    // Deep Agents JS streams tool results under the `tools` node (the Python
    // side calls the model node `model`; the JS graph uses `model_request`).
    if (node === TOOL_NODE) {
      this.metrics.endGeneration();
      this.closeText();
      this.closeReasoning();
      this.printToolResult(message);
      return;
    }
    if (node !== undefined && !MODEL_NODES.has(node)) return;

    this.metrics.beginGeneration();
    // Some providers attach usage to the streamed chunk; the `updates` stream
    // carries it too, so record whichever path reports it first.
    if (message.usage_metadata) this.metrics.addUsage(message.usage_metadata);

    const reasoning =
      typeof message.additional_kwargs?.reasoning_content === "string"
        ? message.additional_kwargs.reasoning_content
        : "";
    const text = contentText(message.content);
    if (reasoning) this.emitReasoning(reasoning);
    if (text) {
      this.openText();
      this.sink.assistantDelta(text);
      this.sawActivity = true;
    }
  }

  private emitReasoning(reasoning: string): void {
    if (!this.showReasoning) {
      if (!this.thinkingAnnounced) {
        this.closeText();
        this.sink.thinking();
        this.thinkingAnnounced = true;
      }
      return;
    }
    if (!this.reasoningOpen) {
      this.closeText();
      this.sink.reasoningStart();
      this.reasoningOpen = true;
    }
    this.sink.reasoningDelta(reasoning);
    this.sawActivity = true;
  }

  private handleUpdate(payload: unknown): void {
    if (!payload || typeof payload !== "object") return;
    for (const [node, update] of Object.entries(payload as Record<string, unknown>)) {
      if (!MODEL_NODES.has(node) || !update || typeof update !== "object") continue;
      const messages = (update as { messages?: LooseMessage[] }).messages ?? [];
      for (const message of messages) {
        this.metrics.endGeneration();
        // Usage usually rides the final model message in this stream.
        if (message.usage_metadata) this.metrics.addUsage(message.usage_metadata);
        for (const call of message.tool_calls ?? []) this.printToolCall(call);
      }
    }
  }

  private printToolCall(call: { name?: string; args?: unknown }): void {
    this.closeText();
    this.closeReasoning();
    this.thinkingAnnounced = false;
    this.sink.toolCall(call.name ?? "tool", clip(safeStringify(call.args), this.maxArgs));
    this.sawActivity = true;
  }

  private printToolResult(message: LooseMessage): void {
    const text = contentText(message.content).trim() || "(no output)";
    this.sink.toolResult(message.name ?? null, clip(text, this.maxResult));
    this.sawActivity = true;
  }

  /** Flush any open block, emit metrics, and return the turn's tallies. */
  finish(): TurnMetrics {
    this.metrics.endGeneration();
    this.closeText();
    this.closeReasoning();
    if (!this.sawActivity) this.sink.noActivity();
    if (this.showMetrics) this.sink.turnMetrics(this.metrics, this.contextWindow);
    return this.metrics;
  }
}

function safeStringify(value: unknown): string {
  try {
    return JSON.stringify(value, (_key, item) => (typeof item === "string" ? item : item), 0) ?? String(value);
  } catch {
    return String(value);
  }
}
