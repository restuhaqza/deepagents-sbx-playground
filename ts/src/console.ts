/**
 * The plain-terminal `OutputSink`.
 *
 * Assistant replies are rendered as Markdown when colour is on and
 * `renderMarkdown` is enabled; otherwise they stream as raw text so piped
 * output stays log-friendly. Reasoning, tool calls, and metrics get their own
 * dim/coloured lines. Output always goes to a single `write` call per line so a
 * partial stream never interleaves.
 */

import { contentText, fmtInt, indent } from "./clip.ts";
import type { NoticeKind, OutputSink, SessionMetricsView, TurnMetricsView } from "./sink.ts";

const COLORS: Record<string, string> = {
  info: "36",
  ok: "32",
  warn: "33",
  error: "31",
  dim: "90",
};

export interface ConsoleOptions {
  noColor?: boolean;
  renderMarkdown?: boolean;
  /** Receives every chunk of text; defaults to `process.stdout.write`. */
  write?: (text: string) => void;
  /** Whether to render ANSI colour; defaults to `process.stdout.isTTY`. */
  isTty?: boolean;
  /** Optional Markdown pretty-printer; when absent, Markdown is passed through. */
  markdown?: (text: string) => string;
}

export class Console implements OutputSink {
  readonly color: boolean;
  readonly renderMarkdown: boolean;
  private readonly out: (text: string) => void;
  private readonly md: ((text: string) => string) | undefined;
  private markdownBuffer: string[] = [];

  constructor(options: ConsoleOptions = {}) {
    const isTty = options.isTty ?? Boolean(process.stdout.isTTY);
    this.color = isTty && !options.noColor && Bun.env.NO_COLOR === undefined;
    this.renderMarkdown = options.renderMarkdown ?? true;
    this.out = options.write ?? ((text) => process.stdout.write(text));
    this.md = options.markdown;
  }

  // -- primitives -------------------------------------------------------

  paint(code: string | undefined, text: string): string {
    if (!this.color || !code) return text;
    return `\u001b[${code}m${text}\u001b[0m`;
  }

  write(text: string): void {
    this.out(text);
  }

  line(text = ""): void {
    this.out(`${text}\n`);
  }

  info(text: string): void {
    this.notice("info", text);
  }
  ok(text: string): void {
    this.notice("ok", text);
  }
  warn(text: string): void {
    this.notice("warn", text);
  }
  error(text: string): void {
    this.notice("error", text);
  }
  dim(text: string): void {
    this.notice("dim", text);
  }

  // -- OutputSink -------------------------------------------------------

  assistantStart(): void {
    this.markdownBuffer = [];
    if (!this.renderMarkdown) {
      this.write(this.paint("1;36", "assistant \u203a "));
      return;
    }
    this.write(`${this.paint("1;36", "assistant \u203a")}\n`);
  }

  assistantDelta(text: string): void {
    if (!this.renderMarkdown) {
      this.write(text);
      return;
    }
    this.markdownBuffer.push(text);
  }

  assistantEnd(): void {
    if (!this.renderMarkdown) {
      this.line();
      return;
    }
    const raw = this.markdownBuffer.join("").trim();
    this.markdownBuffer = [];
    if (!raw) return;
    const rendered = this.md ? this.md(raw) : raw;
    this.write(`${rendered}\n`);
  }

  reasoningStart(): void {
    this.write(this.paint("90", "  \u{1F9E0} "));
  }

  reasoningDelta(text: string): void {
    this.write(this.paint("90", text));
  }

  reasoningEnd(): void {
    this.line();
  }

  thinking(): void {
    this.line(this.paint("90", "  \u{1F9E0} thinking\u2026"));
  }

  toolCall(name: string, args: string): void {
    this.line(`${this.paint("35", `  \u2699 ${name}`)} ${this.paint("90", args)}`);
  }

  toolResult(name: string | null, text: string): void {
    const suffix = name ? ` ${this.paint("90", `[${name}]`)}` : "";
    this.line(`${this.paint("32", "     \u21B3 ")}${this.paint("90", indent(text))}${suffix}`);
  }

  turnMetrics(metrics: TurnMetricsView, contextWindow: number | undefined): void {
    if (metrics.modelCalls === 0) return;
    const speed = metrics.tps ? `${metrics.tps.toFixed(1)} tok/s` : "n/a tok/s";
    let output = `out ${fmtInt(metrics.outputTokens)}`;
    if (metrics.reasoningTokens) output += ` (reasoning ${fmtInt(metrics.reasoningTokens)})`;
    const duration = metrics.generationSeconds ? `${metrics.generationSeconds.toFixed(1)}s` : "n/a";
    this.dim(`  \u23F1  ${speed}  \u00B7  ${output} in ${duration}`);
    if (metrics.contextTokens !== null) {
      const used = fmtInt(metrics.contextTokens);
      if (contextWindow) {
        const percent = (metrics.contextTokens / contextWindow) * 100;
        this.dim(`  \u23E3  context ${used} / ${fmtInt(contextWindow)} tok (${percent.toFixed(1)}%)`);
      } else {
        this.dim(`  \u23E3  context ${used} tok`);
      }
    }
  }

  sessionMetrics(session: SessionMetricsView): void {
    if (session.turns === 0 || session.totalTokens === 0) return;
    const speed = session.tps ? `${session.tps.toFixed(1)} tok/s avg` : "n/a tok/s";
    this.dim(
      `  \u03A3  session  \u00B7  ${session.turns} turn(s)  \u00B7  ` +
        `in ${fmtInt(session.inputTokens)} / out ${fmtInt(session.outputTokens)} tok  \u00B7  ${speed}`,
    );
  }

  noActivity(): void {
    this.dim("  (the agent produced no visible output)");
  }

  notice(kind: NoticeKind, text: string): void {
    const code = COLORS[kind];
    this.line(this.paint(code, text));
  }

  rule(title = ""): void {
    this.line(this.paint("90", "\u2500".repeat(72)));
    if (title) this.line(this.paint("1", title));
  }

  clear(): void {
    this.write(this.color ? "\u001b[2J\u001b[H" : "\n".repeat(40));
  }
}

/** Flatten content the same way the renderer does (re-exported for commands). */
export { contentText };
