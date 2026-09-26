#!/usr/bin/env bun
/**
 * Interactive TypeScript chat playground for **Docker Cloud Sandboxes**.
 *
 * The TypeScript/Bun twin of `chat_playground.py`: a small coding agent whose
 * tools (`execute`, `read_file`, `write_file`, `edit_file`, `ls`, `glob`,
 * `grep`) all run **inside a Docker Cloud Sandbox microVM** — not on your host.
 *
 *     bun run src/index.ts --check        # validate config, no cloud cost
 *     bun run src/index.ts                # start chatting (prompts first)
 *     bun run src/index.ts --plain        # inline REPL instead of the TUI
 *
 * Cloud sandboxes are **billable**, so the default shape is the cheapest
 * `micro`, the TTL is short, and the sandbox is removed on exit.
 */

import { existsSync, readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { MemorySaver } from "@langchain/langgraph";
import { createDeepAgent } from "deepagents";
import { runChecks } from "./checks.ts";
import {
  buildConfig,
  type CliFlags,
  resolvedSystemPrompt,
  cpus as shapeCpus,
  memory as shapeMemory,
} from "./config.ts";
import { Console } from "./console.ts";
import { buildModel } from "./model.ts";
import { runRepl } from "./repl.ts";
import { SbxCli } from "./sbx-cli.ts";
import { SbxSandbox } from "./sbx-sandbox.ts";
import type { AgentLike } from "./turn.ts";

const ENV_FILES = [".env", ".env.local"];

/** Load `.env` then `.env.local`, letting later files win. Returns what loaded. */
export function loadEnvironment(explicit?: string): string[] {
  const candidates = explicit ? [explicit] : ENV_FILES;
  const loaded: string[] = [];
  for (const name of candidates) {
    if (!existsSync(name)) continue;
    for (const line of readFileSync(name, "utf8").split("\n")) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith("#")) continue;
      const eq = trimmed.indexOf("=");
      if (eq === -1) continue;
      const key = trimmed.slice(0, eq).trim();
      let value = trimmed.slice(eq + 1).trim();
      if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) {
        value = value.slice(1, -1);
      }
      Bun.env[key] = value;
    }
    loaded.push(name);
  }
  return loaded;
}

const OPTIONS = {
  "env-file": { type: "string" },
  check: { type: "boolean" },
  provider: { type: "string" },
  model: { type: "string" },
  "base-url": { type: "string" },
  "api-key": { type: "string" },
  temperature: { type: "string" },
  thinking: { type: "string" },
  "reasoning-effort": { type: "string" },
  "show-reasoning": { type: "boolean" },
  "context-window": { type: "string" },
  "system-prompt": { type: "string" },
  "system-prompt-file": { type: "string" },
  "recursion-limit": { type: "string" },
  "no-metrics": { type: "boolean" },
  shape: { type: "string" },
  ttl: { type: "string" },
  timeout: { type: "string" },
  name: { type: "string" },
  "agent-image": { type: "string" },
  local: { type: "boolean" },
  keep: { type: "boolean" },
  yes: { type: "boolean" },
  plain: { type: "boolean" },
  "no-color": { type: "boolean" },
  "no-markdown": { type: "boolean" },
  "download-dir": { type: "string" },
  help: { type: "boolean", short: "h" },
} as const;

function num(value: string | undefined): number | undefined {
  if (value === undefined) return undefined;
  const parsed = Number(value);
  return Number.isNaN(parsed) ? undefined : parsed;
}

export function flagsFromArgv(argv: string[]): {
  flags: CliFlags;
  help: boolean;
  check: boolean;
  plain: boolean;
  envFile?: string;
} {
  const { values } = parseArgs({ args: argv, options: OPTIONS, allowPositionals: true, strict: true });
  const flags: CliFlags = {
    provider: values.provider,
    model: values.model,
    baseUrl: values["base-url"],
    apiKey: values["api-key"],
    temperature: num(values.temperature),
    thinking: values.thinking,
    reasoningEffort: values["reasoning-effort"],
    contextWindow: num(values["context-window"]),
    showReasoning: values["show-reasoning"],
    noMetrics: values["no-metrics"],
    noMarkdown: values["no-markdown"],
    systemPrompt: values["system-prompt"],
    systemPromptFile: values["system-prompt-file"],
    recursionLimit: num(values["recursion-limit"]),
    shape: values.shape,
    ttl: values.ttl,
    timeout: num(values.timeout),
    name: values.name,
    agentImage: values["agent-image"],
    local: values.local,
    keep: values.keep,
    yes: values.yes,
    noColor: values["no-color"],
    downloadDir: values["download-dir"],
  };
  return {
    flags,
    help: Boolean(values.help),
    check: Boolean(values.check),
    plain: Boolean(values.plain),
    envFile: values["env-file"],
  };
}

const USAGE = `Interactive chat playground on a Docker Cloud Sandbox, powered by a Deep Agent (Bun/TypeScript).

Usage: bun run src/index.ts [options]

  --check                  Validate config and auth without creating a sandbox.
  --plain                  Use the inline REPL instead of the full-screen TUI.
  --env-file <path>        Load this env file instead of .env/.env.local.
  --provider <name>        deepseek | openai
  --model <name>           Model name (e.g. deepseek-flash).
  --shape <name>           micro | small | medium | large | xl
  --ttl <duration>         Cloud TTL (e.g. 30m).
  --local                  Use a local microVM instead of the cloud.
  --keep                   Keep the sandbox on exit (still billable).
  --yes                    Skip the confirmation prompt.
  --no-metrics             Hide the tok/s + context line.
  --no-markdown            Render assistant text as plain text.
  --help                   Show this help.

Model, agent, and sandbox settings also come from .env (see .env.example).`;

function printBanner(cfg: ReturnType<typeof buildConfig>, console: Console): void {
  console.rule("Deep Agents \u00D7 Docker Cloud Sandboxes \u2014 TS playground (Bun)");
  console.line(`  model   : ${cfg.model} (${cfg.provider}, thinking=${cfg.thinking})`);
  if (cfg.cloud) {
    console.line(`  target  : cloud ${cfg.shape} (${shapeCpus(cfg)} vCPU / ${shapeMemory(cfg)}), ttl=${cfg.ttl}`);
    console.warn("  cost    : BILLABLE while the sandbox exists (auto-removed on exit)");
  } else {
    console.line(`  target  : local microVM (${cfg.shape})`);
  }
  console.line(`  workdir : /home/agent/workspace`);
  console.line(`  name    : ${cfg.name}`);
  console.line();
}

async function confirm(cfg: ReturnType<typeof buildConfig>, console: Console): Promise<boolean> {
  if (cfg.yes) return true;
  if (!process.stdin.isTTY) {
    console.error("Refusing to create a billable sandbox without a TTY. Re-run with --yes.");
    return false;
  }

  // Read single keypresses in raw mode so one keystroke decides the answer.
  // A line-based readline would swallow the Enter that starts the TUI and/or
  // leave the shared stdin paused, which looks like the program hanging.
  const input = process.stdin;
  const wasRaw = input.isRaw ?? false;
  return new Promise<boolean>((resolve) => {
    const finish = (accepted: boolean): void => {
      input.off("data", onData);
      if (input.isTTY) input.setRawMode(wasRaw);
      input.pause();
      process.stdout.write(accepted ? "y\n" : "n\n");
      resolve(accepted);
    };

    const onData = (chunk: Buffer | string): void => {
      const text = chunk.toString().trim().toLowerCase();
      if (text === "\u0003") {
        // Ctrl-C
        process.stdout.write("\n");
        input.off("data", onData);
        if (input.isTTY) input.setRawMode(wasRaw);
        resolve(false);
        return;
      }
      if (text === "") {
        finish(false); // plain Enter → the default, "No"
        return;
      }
      finish(text === "y" || text === "yes");
    };

    process.stdout.write(console.paint("1;33", "  Create this sandbox and start chatting? [y/N] "));
    if (input.isTTY) input.setRawMode(true);
    input.resume();
    input.on("data", onData);
  });
}

async function main(argv: string[]): Promise<number> {
  const { flags, help, check, plain, envFile } = flagsFromArgv(argv);
  if (help) {
    console.log(USAGE);
    return 0;
  }

  const console_ = new Console({ noColor: true });
  let cfg: ReturnType<typeof buildConfig>;
  try {
    const envFiles = loadEnvironment(envFile);
    cfg = buildConfig(flags, envFiles);
  } catch (error) {
    console_.error(`Configuration error: ${error instanceof Error ? error.message : String(error)}`);
    return 2;
  }

  const out = new Console({ noColor: cfg.noColor, renderMarkdown: cfg.renderMarkdown });
  if (check) return runChecks(cfg, out);

  const useTui = !plain && Boolean(process.stdout.isTTY);
  if (!useTui) printBanner(cfg, out);
  else if (cfg.cloud) out.warn("Cloud sandbox is BILLABLE while it exists (auto-removed on exit).");

  if (!(await confirm(cfg, out))) {
    out.dim("Aborted \u2014 nothing was created.");
    return 1;
  }

  let sandbox: SbxSandbox | undefined;
  try {
    out.info(
      `Creating ${cfg.cloud ? "cloud" : "local"} sandbox '${cfg.name}' (${cfg.shape}: ${shapeCpus(cfg)} vCPU / ${shapeMemory(cfg)}, ttl=${cfg.ttl}) \u2026`,
    );
    const cli = new SbxCli({ cloud: cfg.cloud });
    sandbox = await SbxSandbox.create({
      name: cfg.name,
      cli,
      agent: cfg.agent,
      cpus: cfg.cloud ? shapeCpus(cfg) : undefined,
      memory: cfg.cloud ? shapeMemory(cfg) : undefined,
      ttl: cfg.cloud ? cfg.ttl : undefined,
      onTimeout: cfg.cloud ? "delete" : undefined,
      timeout: cfg.timeout,
      autoRemove: true,
    });
    out.ok(`Sandbox ready: ${sandbox.name} (id=${sandbox.id}, working dir=${sandbox.workingDir})`);

    const agent = (await createDeepAgent({
      model: buildModel(cfg),
      backend: sandbox,
      systemPrompt: resolvedSystemPrompt(cfg),
      checkpointer: new MemorySaver(),
    })) as unknown as AgentLike;

    if (useTui) {
      const { runTui } = await import("./tui.tsx");
      await runTui(cfg, sandbox, agent);
    } else {
      await runRepl(cfg, sandbox, agent, out);
    }
  } catch (error) {
    out.error(`Unexpected error: ${error instanceof Error ? error.message : String(error)}`);
    return 1;
  } finally {
    if (sandbox) {
      if (cfg.keep) {
        out.warn(`Keeping sandbox '${sandbox.name}' (--keep). It is still billable.`);
      } else {
        try {
          await sandbox.close();
          out.dim(`Removed sandbox '${sandbox.name}'.`);
        } catch (error) {
          out.warn(
            `Could not remove the sandbox automatically: ${error instanceof Error ? error.message : String(error)}`,
          );
          out.warn(`Remove it manually with: sbx ${cfg.cloud ? "--cloud " : ""}rm --force ${sandbox.name}`);
        }
      }
    }
  }
  return 0;
}

if (import.meta.main) {
  const code = await main(Bun.argv.slice(2));
  process.exit(code);
}
