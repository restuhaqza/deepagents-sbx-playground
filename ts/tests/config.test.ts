/**
 * Offline tests: pure helpers and config resolution.
 *
 * No network, no sandbox, no `sbx` subprocess. Config tests inject an explicit
 * env map so the developer's real `.env` never leaks in.
 */

import { describe, expect, test } from "bun:test";
import { clip, contentText, fmtInt, indent, safeJson } from "../src/clip.ts";
import { buildConfig, guessContextWindow, resolvedSystemPrompt } from "../src/config.ts";
import { envBool, envFloat, envInt, envIntOpt } from "../src/env.ts";

describe("clip helpers", () => {
  test("clip truncates and notes dropped characters", () => {
    expect(clip("abc", 10)).toBe("abc");
    const clipped = clip("abcdef", 3);
    expect(clipped.startsWith("abc")).toBe(true);
    expect(clipped).toContain("+3 chars");
  });

  test("indent prefixes every line but the first", () => {
    expect(indent("a\nb")).toBe("a\n     b");
  });

  test("contentText flattens blocks", () => {
    expect(contentText("hello")).toBe("hello");
    expect(contentText(null)).toBe("");
    expect(contentText([{ type: "text", text: "a" }, "b", { type: "image" }])).toBe("ab");
  });

  test("fmtInt groups thousands", () => {
    expect(fmtInt(1234567)).toBe("1,234,567");
  });

  test("safeJson tolerates circular values", () => {
    const circular: Record<string, unknown> = {};
    circular.self = circular;
    expect(typeof safeJson(circular)).toBe("string");
  });
});

describe("env readers", () => {
  test("envBool accepts the Python spellings", () => {
    const cases: Array<[string, boolean]> = [
      ["1", true],
      ["true", true],
      ["YES", true],
      ["on", true],
      ["0", false],
      ["nope", false],
    ];
    for (const [value, expected] of cases) {
      Bun.env.CLIP_TEST_FLAG = value;
      expect(envBool("CLIP_TEST_FLAG", !expected)).toBe(expected);
    }
    delete Bun.env.CLIP_TEST_FLAG;
  });

  test("envInt / envFloat fall back on garbage", () => {
    Bun.env.CLIP_TEST_INT = "not-a-number";
    Bun.env.CLIP_TEST_FLOAT = "also-bad";
    expect(envInt("CLIP_TEST_INT", 7)).toBe(7);
    expect(envIntOpt("CLIP_TEST_INT")).toBeUndefined();
    expect(envFloat("CLIP_TEST_FLOAT")).toBeUndefined();
    delete Bun.env.CLIP_TEST_INT;
    delete Bun.env.CLIP_TEST_FLOAT;
  });
});

describe("config", () => {
  const baseEnv = { LLM_API_KEY: "sk-test-key" };

  test("defaults target DeepSeek and a micro cloud sandbox", () => {
    const cfg = buildConfig({}, [], { env: baseEnv, randomId: () => "abcd1234" });
    expect(cfg.provider).toBe("deepseek");
    expect(cfg.model).toBe("deepseek-flash");
    expect(cfg.baseUrl).toBe("https://api.deepseek.com");
    expect(cfg.cloud).toBe(true);
    expect(cfg.shape).toBe("micro");
    expect(cfg.name).toBe("chat-playground-abcd1234");
    expect(cfg.contextWindow).toBe(1_000_000);
  });

  test("flags override env", () => {
    const cfg = buildConfig({ shape: "small", local: true }, [], {
      env: { ...baseEnv, SBX_SHAPE: "medium", SBX_CLOUD: "false" },
    });
    expect(cfg.shape).toBe("small");
    expect(cfg.cloud).toBe(false);
  });

  test("api key falls back to the provider-specific env", () => {
    const cfg = buildConfig({}, [], { env: { DEEPSEEK_API_KEY: "sk-from-deepseek" } });
    expect(cfg.apiKey).toBe("sk-from-deepseek");
  });

  test("invalid provider and shape raise", () => {
    expect(() => buildConfig({ provider: "bogus" }, [], { env: baseEnv })).toThrow(/Unsupported LLM_PROVIDER/);
    expect(() => buildConfig({ shape: "gigantic" }, [], { env: baseEnv })).toThrow(/Unknown SBX_SHAPE/);
  });

  test("metrics and markdown can be disabled", () => {
    const cfg = buildConfig({}, [], { env: { ...baseEnv, AGENT_SHOW_METRICS: "false", RENDER_MARKDOWN: "false" } });
    expect(cfg.showMetrics).toBe(false);
    expect(cfg.renderMarkdown).toBe(false);
    expect(buildConfig({ noMetrics: true, noMarkdown: true }, [], { env: baseEnv }).showMetrics).toBe(false);
  });

  test("context window comes from env, flag, or the model guess", () => {
    expect(buildConfig({}, [], { env: { ...baseEnv, LLM_CONTEXT_WINDOW: "5000" } }).contextWindow).toBe(5000);
    expect(buildConfig({ contextWindow: 1234 }, [], { env: baseEnv }).contextWindow).toBe(1234);
  });

  test("guessContextWindow understands gateway-prefixed names", () => {
    expect(guessContextWindow("deepseek-flash")).toBe(1_000_000);
    expect(guessContextWindow("cmc/deepseek/deepseek-v4.1-flash")).toBe(1_000_000);
    expect(guessContextWindow("deepseek-reasoner")).toBe(128_000);
    expect(guessContextWindow("totally-unknown-model")).toBeUndefined();
  });

  test("the resolved system prompt mentions the workdir and any extra text", () => {
    const cfg = buildConfig({ systemPrompt: "Be terse." }, [], { env: baseEnv });
    const prompt = resolvedSystemPrompt(cfg);
    expect(prompt).toContain("/home/agent/workspace");
    expect(prompt.trimEnd().endsWith("Be terse.")).toBe(true);
  });
});
