/**
 * A small Markdown-to-text renderer for the terminal.
 *
 * Deliberately modest: it strips the syntax that would otherwise litter the
 * transcript (emphasis markers, code fences, link targets) while keeping
 * headings, bullets, and code readable. The Python playground delegates this to
 * Rich; here we keep the same intent without another dependency.
 */

export interface MarkdownOptions {
  /** Colour headings, code language tags, and rules with ANSI codes. */
  color?: boolean;
}

/** Render `markdown` to plain (or lightly coloured) terminal text. */
export function renderMarkdown(markdown: string, options: MarkdownOptions = {}): string {
  const lines = markdown.replace(/\r\n/g, "\n").split("\n");
  const out: string[] = [];
  let inFence = false;

  for (const raw of lines) {
    const line = raw.replace(/\s+$/, "");

    const fence = line.match(/^\s*```(.*)$/);
    if (fence) {
      inFence = !inFence;
      const language = fence[1]?.trim() ?? "";
      if (inFence && language) out.push(dim(language, options));
      continue;
    }
    if (inFence) {
      out.push(`  ${line}`);
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      const text = stripInline(heading[2] ?? "");
      out.push("", headingText(text, heading[1]!.length, options), "");
      continue;
    }

    const bullet = line.match(/^(\s*)[-*+]\s+(.*)$/);
    if (bullet) {
      out.push(`${" ".repeat((bullet[1] ?? "").length)}\u2022 ${stripInline(bullet[2] ?? "")}`);
      continue;
    }

    const ordered = line.match(/^(\s*)(\d+)\.\s+(.*)$/);
    if (ordered) {
      out.push(`${" ".repeat((ordered[1] ?? "").length)}${ordered[2]}. ${stripInline(ordered[3] ?? "")}`);
      continue;
    }

    const quote = line.match(/^\s*>\s?(.*)$/);
    if (quote) {
      out.push(`  \u2502 ${stripInline(quote[1] ?? "")}`);
      continue;
    }

    if (/^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
      out.push("\u2500".repeat(40));
      continue;
    }

    out.push(stripInline(line));
  }

  trimBlankEdges(out);
  return out.join("\n");
}

/** Remove inline emphasis, inline code ticks, and link syntax. */
export function stripInline(text: string): string {
  return (
    text
      // ![alt](src) before [text](url)
      .replace(/!\[([^\]]*)\]\(([^)]+)\)/g, "$1")
      .replace(/\[([^\]]+)\]\(([^)]+)\)/g, "$1 ($2)")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/\*\*([^*]+)\*\*/g, "$1")
      .replace(/__([^_]+)__/g, "$1")
      .replace(/\*([^*]+)\*/g, "$1")
      .replace(/(^|[\s(])_([^_]+)_(?=[\s).,]|$)/g, "$1$2")
  );
}

function trimBlankEdges(lines: string[]): void {
  while (lines.length > 0 && lines[0] === "") lines.shift();
  while (lines.length > 0 && lines[lines.length - 1] === "") lines.pop();
}

function headingText(text: string, level: number, options: MarkdownOptions): string {
  const decorated = level <= 2 ? text.toUpperCase() : text;
  return options.color ? `\u001b[1;36m${decorated}\u001b[0m` : decorated;
}

function dim(text: string, options: MarkdownOptions): string {
  return options.color ? `\u001b[90m${text}\u001b[0m` : text;
}
