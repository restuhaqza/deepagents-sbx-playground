/**
 * The presentation surface a turn writes to.
 *
 * `TurnRenderer` and the slash commands speak only to an `OutputSink`, so the
 * inline console, the Ink TUI, and (in tests) a capture sink all share one
 * agent loop — the TypeScript counterpart of the Python `OutputSink` protocol.
 */

export interface TurnMetricsView {
  tps: number | null;
  inputTokens: number;
  outputTokens: number;
  reasoningTokens: number;
  totalTokens: number;
  modelCalls: number;
  generationSeconds: number;
  contextTokens: number | null;
}

export interface SessionMetricsView {
  turns: number;
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  tps: number | null;
}

export type NoticeKind = "info" | "ok" | "warn" | "error" | "dim" | "plain";

export interface OutputSink {
  assistantStart(): void;
  assistantDelta(text: string): void;
  assistantEnd(): void;
  reasoningStart(): void;
  reasoningDelta(text: string): void;
  reasoningEnd(): void;
  thinking(): void;
  toolCall(name: string, args: string): void;
  toolResult(name: string | null, text: string): void;
  turnMetrics(metrics: TurnMetricsView, contextWindow: number | undefined): void;
  sessionMetrics(session: SessionMetricsView): void;
  noActivity(): void;
  notice(kind: NoticeKind, text: string): void;
  rule(title?: string): void;
  clear(): void;
}

/** Minimal escape-code helper used by the console sink. */
export interface Painted {
  paint(code: string, text: string): string;
}
