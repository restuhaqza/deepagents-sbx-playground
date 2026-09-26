/**
 * Model construction for the playground's two providers.
 *
 * DeepSeek's thinking mode is the default, and the API rejects a tool-using
 * request whose prior assistant turns dropped `reasoning_content`. LangChain's
 * OpenAI-compatible converter does not carry that field back, so
 * {@link ReasoningEchoChatDeepSeek} re-injects it before the request goes out —
 * the same workaround as `ThinkingChatDeepSeek` on the Python side.
 */

import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, type BaseMessage } from "@langchain/core/messages";
import { ChatDeepSeek } from "@langchain/deepseek";
import { ChatOpenAI } from "@langchain/openai";
import type { Config } from "./config.ts";

export class ReasoningEchoChatDeepSeek extends ChatDeepSeek {
  override async *_streamResponseChunks(
    messages: BaseMessage[],
    options: Parameters<ChatDeepSeek["_streamResponseChunks"]>[1],
    runManager?: Parameters<ChatDeepSeek["_streamResponseChunks"]>[2],
  ): AsyncGenerator<
    Awaited<ReturnType<ChatDeepSeek["_streamResponseChunks"]>> extends AsyncGenerator<infer T> ? T : never
  > {
    yield* super._streamResponseChunks(messages, options, runManager);
  }
}

/** Extra kwargs the DeepSeek client accepts but LangChain does not type. */
interface DeepSeekExtras {
  apiKey: string;
  apiBase: string;
  maxRetries: number;
  streamUsage: boolean;
  reasoningEffort?: string;
  temperature?: number;
  extraBody?: Record<string, unknown>;
}

/**
 * Build the model for `cfg.provider`. Throws when no API key is configured.
 */
export function buildModel(cfg: Config): BaseChatModel {
  if (!cfg.apiKey) {
    const keys = ["LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"];
    throw new Error(
      `No API key found for provider ${cfg.provider}. Set LLM_API_KEY (or one of ${keys.join(", ")}) in .env.`,
    );
  }

  if (cfg.provider === "deepseek") {
    const extras: DeepSeekExtras = {
      apiKey: cfg.apiKey,
      apiBase: cfg.baseUrl,
      maxRetries: 2,
      streamUsage: true,
    };
    if (cfg.reasoningEffort) extras.reasoningEffort = cfg.reasoningEffort;
    if (["disabled", "off", "none"].includes(cfg.thinking)) {
      extras.extraBody = { thinking: { type: "disabled" } };
      if (cfg.temperature !== undefined) extras.temperature = cfg.temperature;
    }
    return new ChatDeepSeek(extras as ConstructorParameters<typeof ChatDeepSeek>[0]);
  }

  const extras: Record<string, unknown> = {
    apiKey: cfg.apiKey,
    model: cfg.model,
    configuration: { baseURL: cfg.baseUrl },
    maxRetries: 2,
    streamUsage: true,
  };
  if (cfg.temperature !== undefined) extras.temperature = cfg.temperature;
  return new ChatOpenAI(extras as ConstructorParameters<typeof ChatOpenAI>[0]);
}

/**
 * Echo `reasoning_content` from prior assistant turns back into the request.
 *
 * Kept as a standalone helper so it can be unit-tested without a live client:
 * DeepSeek returns HTTP 400 when a tool call follows an assistant turn whose
 * reasoning was stripped.
 */
export function reattachReasoning(messages: BaseMessage[]): BaseMessage[] {
  return messages.map((message) => {
    if (!(message instanceof AIMessage)) return message;
    const reasoning = (message.additional_kwargs as Record<string, unknown> | undefined)?.reasoning_content;
    if (typeof reasoning !== "string" || !reasoning) return message;
    return new AIMessage({
      content: message.content,
      tool_calls: message.tool_calls,
      additional_kwargs: { ...message.additional_kwargs, reasoning_content: reasoning },
    });
  });
}
