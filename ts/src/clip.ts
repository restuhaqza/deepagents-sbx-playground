/**
 * Small text helpers shared by the renderer, the console, and slash commands.
 */

/** Trim `text` to `limit` characters, noting how much was dropped. */
export function clip(text: string, limit: number): string {
  if (text.length <= limit) return text;
  return `${text.slice(0, limit)}\u2026 (+${text.length - limit} chars)`;
}

/** Indent every line but the first. */
export function indent(text: string, prefix = "     "): string {
  return text.split("\n").join(`\n${prefix}`);
}

/** Flatten LangChain message content (string or content blocks) into text. */
export function contentText(content: unknown): string {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    let out = "";
    for (const block of content) {
      if (typeof block === "string") out += block;
      else if (block && typeof block === "object" && (block as { type?: string }).type === "text") {
        out += String((block as { text?: unknown }).text ?? "");
      }
    }
    return out;
  }
  return content == null ? "" : String(content);
}

/** `1234567` -> `"1,234,567"`. */
export function fmtInt(value: number): string {
  return value.toLocaleString("en-US");
}

/** Pretty-print an unknown value as JSON, falling back to `String`. */
export function safeJson(value: unknown, space?: number): string {
  try {
    return JSON.stringify(value, null, space) ?? String(value);
  } catch {
    return String(value);
  }
}
