/**
 * Token + timing metrics, mirroring the Python `TurnMetrics` / `SessionMetrics`.
 *
 * `contextTokens` is the prompt size of the *last* model call (the current
 * context), while `inputTokens` sums every call in the turn (billed input).
 * `tps` divides output tokens by *model generation* time only, so sandbox
 * round-trips do not flatter or penalize the throughput number.
 */

export interface UsageLike {
  input_tokens?: number | null;
  output_tokens?: number | null;
  total_tokens?: number | null;
  output_token_details?: { reasoning?: number | null } | null;
}

export class TurnMetrics {
  contextTokens: number | null = null;
  inputTokens = 0;
  outputTokens = 0;
  reasoningTokens = 0;
  totalTokens = 0;
  modelCalls = 0;
  generationSeconds = 0;

  private generationStartedAt: number | null = null;

  beginGeneration(now: number = performance.now()): void {
    if (this.generationStartedAt === null) this.generationStartedAt = now;
  }

  endGeneration(now: number = performance.now()): void {
    if (this.generationStartedAt !== null) {
      this.generationSeconds += (now - this.generationStartedAt) / 1000;
      this.generationStartedAt = null;
    }
  }

  addUsage(usage: UsageLike | null | undefined): void {
    if (!usage) return;
    this.modelCalls += 1;
    const prompt = usage.input_tokens;
    if (prompt != null) {
      this.inputTokens += prompt;
      this.contextTokens = prompt;
    }
    this.outputTokens += usage.output_tokens ?? 0;
    this.totalTokens += usage.total_tokens ?? 0;
    this.reasoningTokens += usage.output_token_details?.reasoning ?? 0;
  }

  /** Output tokens per second of model generation, or `null` when unknown. */
  get tps(): number | null {
    if (this.generationSeconds > 0 && this.outputTokens > 0) {
      return this.outputTokens / this.generationSeconds;
    }
    return null;
  }
}

export class SessionMetrics {
  turns = 0;
  inputTokens = 0;
  outputTokens = 0;
  totalTokens = 0;
  generationSeconds = 0;

  add(turn: TurnMetrics): void {
    this.turns += 1;
    this.inputTokens += turn.inputTokens;
    this.outputTokens += turn.outputTokens;
    this.totalTokens += turn.totalTokens;
    this.generationSeconds += turn.generationSeconds;
  }

  get tps(): number | null {
    if (this.generationSeconds > 0 && this.outputTokens > 0) {
      return this.outputTokens / this.generationSeconds;
    }
    return null;
  }
}
