/**
 * Test doubles shared by the offline suites.
 *
 * `RecordingSink` implements `OutputSink` and remembers every call, so renderer
 * and command behaviour can be asserted without a terminal. `FakeSandbox`
 * mimics the `sbx`-backed backend with in-memory data.
 */

import type { SbxSandbox } from "../src/sbx-sandbox.ts";
import type { NoticeKind, OutputSink, SessionMetricsView, TurnMetricsView } from "../src/sink.ts";

export const RECORDING = true;

export class RecordingSink implements OutputSink {
  readonly events: string[] = [];
  readonly notices: Array<[NoticeKind, string]> = [];
  readonly calls: Array<[string, string]> = [];
  readonly results: Array<[string | null, string]> = [];
  readonly metricsSeen: TurnMetricsView[] = [];
  readonly sessionsSeen: SessionMetricsView[] = [];
  readonly rules: string[] = [];
  readonly reasoning: string[] = [];
  private assistant = "";
  private assistantChunks: string[] = [];

  assistantStart(): void {
    this.events.push("assistantStart");
    this.assistantChunks = [];
  }
  assistantDelta(text: string): void {
    this.assistantChunks.push(text);
  }
  assistantEnd(): void {
    this.events.push("assistantEnd");
    this.assistant += this.assistantChunks.join("");
  }
  reasoningStart(): void {
    this.events.push("reasoningStart");
  }
  reasoningDelta(text: string): void {
    this.reasoning.push(text);
  }
  reasoningEnd(): void {
    this.events.push("reasoningEnd");
  }
  thinking(): void {
    this.events.push("thinking");
  }
  toolCall(name: string, args: string): void {
    this.calls.push([name, args]);
  }
  toolResult(name: string | null, text: string): void {
    this.results.push([name, text]);
  }
  turnMetrics(metrics: TurnMetricsView, _contextWindow: number | undefined): void {
    this.events.push("turnMetrics");
    this.metricsSeen.push(metrics);
  }
  sessionMetrics(session: SessionMetricsView): void {
    this.sessionsSeen.push(session);
  }
  noActivity(): void {
    this.events.push("noActivity");
  }
  notice(kind: NoticeKind, text: string): void {
    this.notices.push([kind, text]);
  }
  rule(title = ""): void {
    this.rules.push(title);
  }
  clear(): void {
    this.events.push("clear");
  }

  /** All assistant text emitted so far. */
  assistantText(): string {
    return this.assistant;
  }

  /** Notice text plus assistant text, joined, for substring assertions. */
  joined(): string {
    return [this.assistant, ...this.notices.map(([, text]) => text), ...this.results.map(([, text]) => text)].join(
      "\n",
    );
  }
}

/** Minimal `SbxSandbox` stand-in backed by in-memory values. */
export class FakeSandbox {
  readonly name = "fake-sbx";
  readonly id = "fake-id";
  readonly workingDir = "/home/agent/workspace";
  readonly cloud = true;

  lsResult: { error?: string; files: Array<{ path: string; is_dir: boolean; size?: number }> } = {
    files: [{ path: "/home/agent/workspace/main.py", is_dir: false, size: 42 }],
  };
  readResult: { error?: string; content?: string | Uint8Array; totalLines?: number } = {
    content: "print('hi')\n",
    totalLines: 1,
  };
  downloadResult: Array<{ path: string; content: Uint8Array | null; error: string | null }> = [
    { path: "/home/agent/workspace/main.py", content: new TextEncoder().encode("downloaded"), error: null },
  ];
  ttlValue: Record<string, unknown> | undefined = { expires_at: "2026-01-01T00:00:00Z" };
  extendValue: Record<string, unknown> | undefined = { ttl: "15m" };

  async ls(path: string) {
    void path;
    return { error: this.lsResult.error, files: this.lsResult.files };
  }
  async read(path: string) {
    void path;
    return { error: this.readResult.error, content: this.readResult.content, totalLines: this.readResult.totalLines };
  }
  async downloadFiles(paths: string[]) {
    void paths;
    return this.downloadResult;
  }
  async ttl() {
    return this.ttlValue;
  }
  async extendTtl(duration: string) {
    void duration;
    return this.extendValue;
  }

  asSandbox(): SbxSandbox {
    return this as unknown as SbxSandbox;
  }
}
