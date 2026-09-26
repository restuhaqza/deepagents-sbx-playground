/**
 * One agent turn: stream the graph, feed the renderer, return the metrics.
 */

import type { Thread } from "./commands.ts";
import type { Config } from "./config.ts";
import type { TurnMetrics } from "./metrics.ts";
import { TurnRenderer } from "./renderer.ts";
import type { OutputSink } from "./sink.ts";

/** The slice of a compiled Deep Agent the playground actually calls. */
export interface AgentLike {
  stream(
    input: { messages: Array<{ role: string; content: string }> },
    options: { configurable: { thread_id: string }; recursion_limit: number; streamMode: string[] },
  ): AsyncIterable<[string, unknown]>;
}

/** Run one user request through the agent, rendering as it streams. */
export async function runTurn(
  text: string,
  cfg: Config,
  agent: AgentLike,
  sink: OutputSink,
  thread: Thread,
): Promise<TurnMetrics> {
  const renderer = new TurnRenderer(sink, {
    showReasoning: cfg.showReasoning,
    showMetrics: cfg.showMetrics,
    contextWindow: cfg.contextWindow,
  });

  try {
    const stream = await agent.stream(
      { messages: [{ role: "user", content: text }] },
      {
        configurable: { thread_id: thread.id },
        recursion_limit: cfg.recursionLimit,
        streamMode: ["messages", "updates"],
      },
    );
    for await (const [mode, payload] of stream) {
      renderer.handle(mode, payload);
    }
  } catch (error) {
    if (isRecursionError(error)) {
      sink.notice("error", `\nHit the recursion limit (${cfg.recursionLimit} steps). The turn was stopped.`);
      sink.notice("dim", "Raise AGENT_RECURSION_LIMIT or --recursion-limit to allow longer runs.");
    } else if (isAbort(error)) {
      sink.notice("error", "\nTurn interrupted.");
    } else {
      sink.notice("error", `\nTurn failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  return renderer.finish();
}

function isRecursionError(error: unknown): boolean {
  if (!(error instanceof Error)) return false;
  return error.name.includes("GraphRecursion") || /recursion limit/i.test(error.message);
}

function isAbort(error: unknown): boolean {
  return error instanceof Error && (error.name === "AbortError" || /aborted/i.test(error.message));
}
