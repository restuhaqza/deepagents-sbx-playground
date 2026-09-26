/**
 * Offline tests for model construction.
 *
 * These only inspect the constructed client — no network calls. They exist
 * because two constructor mistakes both fail late and confusingly live:
 * omitting `model` (ChatDeepSeek falls back to "gpt-3.5-turbo", which
 * DeepSeek rejects with a 400) and passing `apiBase` (an unsupported field, so
 * the configured base URL was silently ignored).
 */

import { describe, expect, test } from "bun:test";
import type { BaseMessage } from "@langchain/core/messages";
import { AIMessage, HumanMessage } from "@langchain/core/messages";
import { ChatDeepSeek } from "@langchain/deepseek";
import { ChatOpenAI } from "@langchain/openai";
import { buildConfig } from "../src/config.ts";
import { buildModel, reattachReasoning } from "../src/model.ts";

const baseEnv = { LLM_API_KEY: "sk-test-key" };

/** The OpenAI client config LangChain derives from our constructor fields. */
function clientConfig(model: unknown): Record<string, unknown> {
  return ((model as { clientConfig?: Record<string, unknown> }).clientConfig ?? {}) as Record<string, unknown>;
}

/** Read a constructor field the base type does not declare. */
function field<T>(model: unknown, name: string): T {
  return (model as Record<string, unknown>)[name] as T;
}

describe("buildModel — deepseek", () => {
  test("passes the configured model, not the gpt-3.5-turbo default", () => {
    const model = buildModel(buildConfig({}, [], { env: baseEnv }));
    expect(model).toBeInstanceOf(ChatDeepSeek);
    expect(field<string>(model, "model")).toBe("deepseek-flash");
  });

  test("honours the configured base URL", () => {
    const cfg = buildConfig({ baseUrl: "https://my-gateway.test/v1" }, [], { env: baseEnv });
    expect(clientConfig(buildModel(cfg)).baseURL).toBe("https://my-gateway.test/v1");
  });

  test("falls back to the official DeepSeek endpoint", () => {
    expect(clientConfig(buildModel(buildConfig({}, [], { env: baseEnv }))).baseURL).toBe("https://api.deepseek.com");
  });

  test("enables streamed usage so metrics work", () => {
    expect(field<boolean>(buildModel(buildConfig({}, [], { env: baseEnv })), "streamUsage")).toBe(true);
  });

  test("thinking disabled sets the request body and keeps the temperature", () => {
    const cfg = buildConfig({ thinking: "disabled", temperature: 0.3 }, [], { env: baseEnv });
    const model = buildModel(cfg);
    expect(field<unknown>(model, "modelKwargs")).toEqual({ thinking: { type: "disabled" } });
    expect(field<number>(model, "temperature")).toBe(0.3);
  });

  test("thinking enabled leaves the request body alone", () => {
    const model = buildModel(buildConfig({}, [], { env: baseEnv }));
    expect(field<unknown>(model, "modelKwargs") ?? {}).toEqual({});
  });

  test("a missing key raises before any request", () => {
    const cfg = buildConfig({}, [], { env: {} });
    expect(() => buildModel(cfg)).toThrow(/No API key/);
  });
});

describe("buildModel — openai", () => {
  test("passes the model and base URL through", () => {
    const cfg = buildConfig({ provider: "openai", baseUrl: "https://openai.test/v1" }, [], { env: baseEnv });
    const model = buildModel(cfg);
    expect(model).toBeInstanceOf(ChatOpenAI);
    expect(field<string>(model, "model")).toBe("gpt-4.1-mini");
    expect(clientConfig(model).baseURL).toBe("https://openai.test/v1");
  });
});

describe("reattachReasoning", () => {
  test("re-injects reasoning_content onto assistant turns", () => {
    const messages: BaseMessage[] = [
      new HumanMessage("hi"),
      new AIMessage({
        content: "on it",
        tool_calls: [{ name: "execute", args: {}, id: "c1", type: "tool_call" }],
        additional_kwargs: { reasoning_content: "I should call the tool." },
      }),
    ];
    const out = reattachReasoning(messages);
    const assistant = out[1] as AIMessage;
    expect(assistant.additional_kwargs.reasoning_content).toBe("I should call the tool.");
    expect(assistant.tool_calls?.[0]?.name).toBe("execute");
  });

  test("leaves messages without reasoning untouched", () => {
    const messages: BaseMessage[] = [new HumanMessage("hi")];
    expect(reattachReasoning(messages)[0]).toBe(messages[0]);
  });
});
