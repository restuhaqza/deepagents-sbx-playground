/**
 * The inline (`--plain`) chat loop: one sandbox, one agent, one conversation.
 */

import { createInterface } from "node:readline";
import { handleCommand, type Thread } from "./commands.ts";
import type { Config } from "./config.ts";
import type { Console } from "./console.ts";
import { SessionMetrics } from "./metrics.ts";
import type { SbxSandbox } from "./sbx-sandbox.ts";
import { type AgentLike, runTurn } from "./turn.ts";

export async function runRepl(cfg: Config, sandbox: SbxSandbox, agent: AgentLike, console: Console): Promise<void> {
  const thread: Thread = { id: crypto.randomUUID().replace(/-/g, "") };
  const session = new SessionMetrics();
  console.rule();
  console.dim("Type /help for commands. Ctrl-C or /exit to leave.");
  console.line();

  const rl = createInterface({ input: process.stdin, output: process.stdout, terminal: Boolean(process.stdin.isTTY) });
  let closed = false;
  rl.on("close", () => {
    closed = true;
  });

  const ask = (): Promise<string> =>
    new Promise((resolve) => rl.question(console.paint("1;32", "you \u203a "), resolve));

  while (!closed) {
    let line: string;
    try {
      line = await ask();
    } catch {
      break;
    }

    const text = line.trim();
    if (!text) continue;

    if (text.startsWith("/")) {
      if (!(await handleCommand(text, cfg, sandbox, console, thread))) break;
      continue;
    }

    console.line();
    const metrics = await runTurn(text, cfg, agent, console, thread);
    session.add(metrics);
    if (cfg.showMetrics) console.sessionMetrics(session);
    console.line();
  }

  rl.close();
}
