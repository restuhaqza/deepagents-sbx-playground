/** Offline tests for the Markdown renderer. */

import { describe, expect, test } from "bun:test";
import { renderMarkdown, stripInline } from "../src/markdown.ts";

describe("stripInline", () => {
  test("removes emphasis markers", () => {
    expect(stripInline("This is **bold** text.")).toBe("This is bold text.");
    expect(stripInline("*italic* here")).toBe("italic here");
    expect(stripInline("__also bold__")).toBe("also bold");
  });

  test("unwraps inline code and links", () => {
    expect(stripInline("use `bun test` now")).toBe("use bun test now");
    expect(stripInline("see [the docs](https://example.com)")).toBe("see the docs (https://example.com)");
    expect(stripInline("![alt](image.png)")).toBe("alt");
  });
});

describe("renderMarkdown", () => {
  test("headings, bullets, and bold are consumed", () => {
    const out = renderMarkdown("# Title\n\nThis is **bold** text.\n\n- one\n- two");
    expect(out).toContain("TITLE");
    expect(out).toContain("bold text.");
    expect(out).toContain("\u2022 one");
    expect(out).not.toContain("**");
    expect(out).not.toContain("# Title");
  });

  test("fenced code keeps its body and drops the fence", () => {
    const out = renderMarkdown("```ts\nconst x = 1;\n```");
    expect(out).toContain("const x = 1;");
    expect(out).not.toContain("```");
  });

  test("block quotes and rules are redrawn", () => {
    const out = renderMarkdown("> quoted\n\n---");
    expect(out).toContain("\u2502 quoted");
    expect(out).toContain("\u2500".repeat(40));
  });

  test("empty input renders empty", () => {
    expect(renderMarkdown("")).toBe("");
    expect(renderMarkdown("\n\n")).toBe("");
  });
});
