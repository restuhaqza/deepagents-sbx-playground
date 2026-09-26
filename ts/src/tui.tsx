/**
 * Full-screen TUI for the TS playground, built with Ink (React for terminals).
 *
 * Layout: a scrollable transcript, a status line, and the input box. Assistant
 * replies render as Markdown when `renderMarkdown` is on; tool calls appear as
 * compact cards with args and result. The agent loop is the same {@link runTurn}
 * used by the REPL — this module only supplies a different `OutputSink`.
 *
 * Input is read with a readline loop in non-terminal mode: the user keeps their
 * normal line editing, while Ink owns the display above. Each answered line is
 * dispatched to {@link dispatchLine}, which is also the seam the headless tests
 * drive directly.
 */

import { createInterface } from "node:readline";
import { Box, render, Text, useApp, useStdout } from "ink";
import type React from "react";
import { useEffect, useState } from "react";
import { fmtInt } from "./clip.ts";
import { handleCommand, type Thread } from "./commands.ts";
import type { Config } from "./config.ts";
import { renderMarkdown } from "./markdown.ts";
import { SessionMetrics } from "./metrics.ts";
import type { SbxSandbox } from "./sbx-sandbox.ts";
import type { NoticeKind, OutputSink, TurnMetricsView } from "./sink.ts";
import { type AgentLike, runTurn } from "./turn.ts";

export type Line =
  | { kind: "user"; text: string }
  | { kind: "assistant"; text: string }
  | { kind: "reasoning"; text: string }
  | { kind: "tool"; name: string; args: string; result?: string }
  | { kind: "notice"; variant: NoticeKind; text: string }
  | { kind: "metrics"; text: string };

export interface Status {
  tps: number | null;
  context: number | null;
}

/** Format the metric line shown after a turn completes. */
export function metricsLine(metrics: TurnMetricsView, contextWindow: number | undefined): string {
  if (metrics.modelCalls === 0) return "";
  const speed = metrics.tps ? `${metrics.tps.toFixed(1)} tok/s` : "n/a tok/s";
  let output = `out ${fmtInt(metrics.outputTokens)}`;
  if (metrics.reasoningTokens) output += ` (reasoning ${fmtInt(metrics.reasoningTokens)})`;
  const duration = metrics.generationSeconds ? `${metrics.generationSeconds.toFixed(1)}s` : "n/a";
  let text = `\u23F1  ${speed}  \u00B7  ${output} in ${duration}`;
  if (metrics.contextTokens !== null) {
    text += contextWindow
      ? `  \u00B7  ctx ${fmtInt(metrics.contextTokens)} / ${fmtInt(contextWindow)} tok (${((metrics.contextTokens / contextWindow) * 100).toFixed(1)}%)`
      : `  \u00B7  ctx ${fmtInt(metrics.contextTokens)} tok`;
  }
  return text;
}

/** Format the persistent status bar for the TUI and the REPL banner. */
export function statusLine(cfg: Config, sandbox: SbxSandbox, status: Status, busy: boolean): string {
  const ttl = cfg.cloud ? ` \u00B7 ttl ${cfg.ttl}` : "";
  const speed = status.tps ? `${status.tps.toFixed(0)} tok/s` : "-- tok/s";
  let ctx = "ctx --";
  if (status.context !== null) {
    ctx = cfg.contextWindow
      ? `ctx ${fmtInt(status.context)} (${((status.context / cfg.contextWindow) * 100).toFixed(2)}%)`
      : `ctx ${fmtInt(status.context)} tok`;
  }
  const target = `${cfg.cloud ? "cloud" : "local"}:${sandbox.name}`;
  return ` ${cfg.model} \u00B7 ${target}${ttl} \u00B7 ${speed} \u00B7 ${ctx}${busy ? " \u00B7 running\u2026" : ""} `;
}

/**
 * An `OutputSink` that appends transcript lines and updates the status bar.
 * Owned by {@link ChatController}, so it does not depend on React internals.
 */
export class TuiSink implements OutputSink {
  readonly lines: Line[] = [];
  status: Status = { tps: null, context: null };
  busy = false;
  session = new SessionMetrics();

  private onChange: (() => void) | null = null;
  private assistantIndex: number | null = null;
  private reasoningIndex: number | null = null;
  private lastToolIndex: number | null = null;

  /** Register the callback used to trigger a re-render. */
  onChangeSet(handler: () => void): void {
    this.onChange = handler;
  }

  push(line: Line): void {
    this.lines.push(line);
    this.touch();
  }

  private touch(): void {
    this.onChange?.();
  }

  /** Public alias so the dispatcher can trigger a re-render after mutating flags. */
  refresh(): void {
    this.touch();
  }

  private update(index: number, mutate: (line: Line) => Line): void {
    const line = this.lines[index];
    if (line) this.lines[index] = mutate(line);
    this.touch();
  }

  assistantStart(): void {
    this.lines.push({ kind: "assistant", text: "" });
    this.assistantIndex = this.lines.length - 1;
    this.touch();
  }

  assistantDelta(text: string): void {
    if (this.assistantIndex === null) this.assistantStart();
    this.update(this.assistantIndex!, (line) =>
      line.kind === "assistant" ? { ...line, text: line.text + text } : line,
    );
  }

  assistantEnd(): void {
    this.assistantIndex = null;
  }

  reasoningStart(): void {
    this.lines.push({ kind: "reasoning", text: "" });
    this.reasoningIndex = this.lines.length - 1;
    this.touch();
  }

  reasoningDelta(text: string): void {
    if (this.reasoningIndex === null) this.reasoningStart();
    this.update(this.reasoningIndex!, (line) =>
      line.kind === "reasoning" ? { ...line, text: line.text + text } : line,
    );
  }

  reasoningEnd(): void {
    this.reasoningIndex = null;
  }

  thinking(): void {
    this.push({ kind: "notice", variant: "dim", text: "  \u{1F9E0} thinking\u2026" });
  }

  toolCall(name: string, args: string): void {
    this.lines.push({ kind: "tool", name, args });
    this.lastToolIndex = this.lines.length - 1;
    this.touch();
  }

  toolResult(_name: string | null, text: string): void {
    if (this.lastToolIndex !== null) {
      this.update(this.lastToolIndex, (line) => (line.kind === "tool" ? { ...line, result: text } : line));
    } else {
      this.push({ kind: "notice", variant: "dim", text: `\u21B3 ${text}` });
    }
  }

  turnMetrics(metrics: TurnMetricsView, contextWindow: number | undefined): void {
    this.status = {
      tps: metrics.tps ?? this.status.tps,
      context: metrics.contextTokens ?? this.status.context,
    };
    const text = metricsLine(metrics, contextWindow);
    if (text) this.push({ kind: "metrics", text });
  }

  sessionMetrics(_session: SessionMetrics): void {
    /* the status line already reflects the latest usage */
  }

  noActivity(): void {
    this.push({ kind: "notice", variant: "dim", text: "  (the agent produced no visible output)" });
  }

  notice(kind: NoticeKind, text: string): void {
    this.push({ kind: "notice", variant: kind, text });
  }

  rule(title = ""): void {
    this.push({ kind: "notice", variant: "dim", text: title ? `\u2500\u2500 ${title}` : "\u2500".repeat(48) });
  }

  clear(): void {
    this.lines.length = 0;
    this.touch();
  }
}

/**
 * Drives one user line: slash commands go to {@link handleCommand}, everything
 * else runs a turn. Returns `false` when the line asked to exit.
 *
 * Kept free of React so tests can exercise it without mounting Ink.
 */
export async function dispatchLine(
  raw: string,
  cfg: Config,
  sandbox: SbxSandbox,
  agent: AgentLike,
  sink: TuiSink,
  thread: Thread,
): Promise<boolean> {
  const text = raw.trim();
  if (!text) return true;

  if (text.startsWith("/")) {
    return handleCommand(text, cfg, sandbox, sink, thread);
  }

  sink.push({ kind: "user", text });
  sink.busy = true;
  sink.refresh();
  try {
    const metrics = await runTurn(text, cfg, agent, sink, thread);
    sink.session.add(metrics);
    if (cfg.showMetrics) sink.sessionMetrics(sink.session);
  } finally {
    sink.busy = false;
    sink.refresh();
  }
  return true;
}

// ---------------------------------------------------------------------------
// Ink view
// ---------------------------------------------------------------------------

function LineView({ line, color }: { line: Line; color: boolean }): React.ReactElement | null {
  switch (line.kind) {
    case "user":
      return (
        <Box marginTop={1}>
          <Text color={color ? "green" : undefined} bold>
            {"you \u203A "}
          </Text>
          <Text>{line.text}</Text>
        </Box>
      );
    case "assistant":
      return (
        <Box flexDirection="column" marginBottom={1}>
          <Text color={color ? "cyan" : undefined} bold>
            {"assistant \u203A"}
          </Text>
          <Text>{renderMarkdown(line.text) || "\u2026"}</Text>
        </Box>
      );
    case "reasoning":
      return (
        <Text color={color ? "gray" : undefined}>
          {"\u{1F9E0} "}
          {line.text}
        </Text>
      );
    case "tool":
      return (
        <Box flexDirection="column" marginBottom={1}>
          <Text color={color ? "magenta" : undefined}>{`\u2699 ${line.name}`}</Text>
          <Text color={color ? "gray" : undefined}>{`  ${line.args}`}</Text>
          {line.result !== undefined ? (
            <Text color={color ? "gray" : undefined}>{`  \u21B3 ${line.result}`}</Text>
          ) : null}
        </Box>
      );
    case "notice": {
      const palette: Record<string, string> = { ok: "green", warn: "yellow", error: "red", info: "cyan", dim: "gray" };
      return <Text color={color ? palette[line.variant] : undefined}>{line.text}</Text>;
    }
    case "metrics":
      return <Text color={color ? "gray" : undefined}>{line.text}</Text>;
    default:
      return null;
  }
}

export function ChatApp({
  cfg,
  sandbox,
  agent,
  sink,
  thread,
}: {
  cfg: Config;
  sandbox: SbxSandbox;
  agent: AgentLike;
  sink: TuiSink;
  thread: Thread;
}): React.ReactElement {
  const { exit } = useApp();
  const { stdout } = useStdout();
  const [, force] = useState(0);
  const color = !cfg.noColor && Boolean(process.stdout.isTTY);

  useEffect(() => {
    sink.onChangeSet(() => force((value) => value + 1));
    const input = process.stdin;
    // `terminal: false` keeps the terminal in cooked mode so the user gets
    // normal line editing; leaf off the raw-mode state the confirm prompt set.
    const rl = createInterface({ input, terminal: false });
    rl.on("line", (raw) => {
      void dispatchLine(raw, cfg, sandbox, agent, sink, thread).then((keepGoing) => {
        if (!keepGoing) {
          rl.close();
          exit();
        }
      });
    });
    return () => {
      sink.onChangeSet(() => {});
      rl.close();
    };
  }, [cfg, sandbox, agent, sink, thread, exit]);

  const rows = stdout?.rows ?? 30;
  return (
    <Box flexDirection="column" height={rows}>
      <Box flexGrow={1} flexDirection="column" paddingX={1}>
        {sink.lines.map((line, index) => (
          // The transcript is append-only, so an index key is stable here.
          // biome-ignore lint/suspicious/noArrayIndexKey: append-only list
          <LineView key={index} line={line} color={color} />
        ))}
      </Box>
      <Box paddingX={1}>
        <Text color={color ? "gray" : undefined}>{statusLine(cfg, sandbox, sink.status, sink.busy)}</Text>
      </Box>
      <Box paddingX={1}>
        <Text color={color ? "green" : undefined}>{"\u203A "}</Text>
        <Text color={color ? "gray" : undefined}>
          {`ask the agent to write, run, or edit code \u00B7 /help \u00B7 ctrl+c to quit`}
        </Text>
      </Box>
    </Box>
  );
}

/** Launch the Ink TUI. Resolves when the user quits (ctrl+c) or stdin closes. */
export async function runTui(cfg: Config, sandbox: SbxSandbox, agent: AgentLike): Promise<void> {
  const sink = new TuiSink();
  const thread: Thread = { id: crypto.randomUUID().replace(/-/g, "") };
  const app = render(<ChatApp cfg={cfg} sandbox={sandbox} agent={agent} sink={sink} thread={thread} />, {
    exitOnCtrlC: true,
  });
  await app.waitUntilExit();
}
