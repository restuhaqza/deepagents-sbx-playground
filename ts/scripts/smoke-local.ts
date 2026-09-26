/**
 * Manual end-to-end smoke test: a real local `sbx` sandbox driven through
 * `SbxSandbox` + a scripted model + `createDeepAgent`.
 *
 * Run with:  bun run scripts/smoke-local.ts
 *
 * Costs nothing (local microVM) and removes its own sandbox.
 */

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, AIMessageChunk } from "@langchain/core/messages";
import type { ChatGenerationChunk, ChatResult } from "@langchain/core/outputs";
import { MemorySaver } from "@langchain/langgraph";
import { createDeepAgent } from "deepagents";
import { buildConfig } from "../src/config.ts";
import { Console } from "../src/console.ts";
import { SbxCli } from "../src/sbx-cli.ts";
import { SbxSandbox } from "../src/sbx-sandbox.ts";
import { TurnRenderer } from "../src/renderer.ts";
import { runTurn } from "../src/turn.ts";

const script = [
  new AIMessage({
    content: "",
    tool_calls: [
      {
        name: "write_file",
        args: { file_path: "/home/agent/workspace/smoke.txt", content: "hello from bun\n" },
        id: "c1",
      },
    ],
  }),
  new AIMessage({
    content: "",
    tool_calls: [{ name: "execute", args: { command: "cat /home/agent/workspace/smoke.txt" }, id: "c2" }],
  }),
  new AIMessage({ content: "## Done\n\nWrote and read `smoke.txt` inside the sandbox." }),
];

class ScriptedModel extends BaseChatModel {
  private index = 0;

  constructor() {
    super({});
  }

  _llmType(): string {
    return "scripted-smoke";
  }

  override bindTools(): this {
    return this;
  }

  override async _generate(): Promise<ChatResult> {
    const message = script[Math.min(this.index, script.length - 1)]!;
    this.index += 1;
    return { generations: [{ message, text: "" }] };
  }

  override async *_streamResponseChunks(): AsyncGenerator<ChatGenerationChunk> {
    const message = script[Math.min(this.index, script.length - 1)]!;
    this.index += 1;
    if (message.tool_calls.length > 0) {
      const call = message.tool_calls[0]!;
      yield {
        message: new AIMessageChunk({
          content: "",
          tool_call_chunks: [{ name: call.name, args: JSON.stringify(call.args), id: call.id, index: 0 }],
        }),
        text: "",
      } as ChatGenerationChunk;
    } else {
      for (const word of String(message.content).split(" ")) {
        yield { message: new AIMessageChunk({ content: `${word} ` }), text: "" } as ChatGenerationChunk;
      }
      yield {
        message: new AIMessageChunk({
          content: "",
          usage_metadata: { input_tokens: 1234, output_tokens: 42, total_tokens: 1276 },
        }),
        text: "",
      } as ChatGenerationChunk;
    }
  }
}

const cfg = buildConfig({ local: true, name: `ts-smoke-${Date.now().toString(36)}` }, [], {
  env: { LLM_API_KEY: "sk-scripted" },
});
const out = new Console({ noColor: true, renderMarkdown: true, isTty: false });

const cli = new SbxCli({ cloud: cfg.cloud });
const sandbox = await SbxSandbox.create({ name: cfg.name, cli, agent: cfg.agent, timeout: cfg.timeout, autoRemove: true });
out.ok(`sandbox up: ${sandbox.name}`);

try {
  const agent = createDeepAgent({
    model: new ScriptedModel(),
    backend: sandbox,
    systemPrompt: "smoke test",
    checkpointer: new MemorySaver(),
  }) as unknown as Parameters<typeof runTurn>[2];

  const metrics = await runTurn("write and read smoke.txt", cfg, agent, out, { id: "smoke-thread" });
  out.rule("verification via /ls and /read");
  const listing = await sandbox.ls(sandbox.workingDir);
  out.line(JSON.stringify(listing, null, 2).slice(0, 600));
  const read = await sandbox.read("/home/agent/workspace/smoke.txt");
  out.line(`read content: ${JSON.stringify(read.content)}`);
  out.line(`metrics: calls=${metrics.modelCalls} ctx=${metrics.contextTokens} out=${metrics.outputTokens}`);
} finally {
  await sandbox.close();
  out.dim(`sandbox removed: ${sandbox.name}`);
}
