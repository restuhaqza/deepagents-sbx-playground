/**
 * Slash commands, shared by the REPL and the TUI.
 *
 * Handlers receive the live config, sandbox, and a sink so they can report
 * errors and results without knowing which UI is driving them.
 */

import { mkdirSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { safeJson } from "./clip.ts";
import type { Config } from "./config.ts";
import { HELP, shapeSummary } from "./config.ts";
import type { SbxSandbox } from "./sbx-sandbox.ts";
import type { NoticeKind, OutputSink } from "./sink.ts";

export interface Thread {
  id: string;
}

export type CommandHandler = (
  args: string[],
  cfg: Config,
  sandbox: SbxSandbox,
  sink: OutputSink,
  thread: Thread,
) => void | Promise<void>;

export const EXIT_COMMANDS = new Set(["/exit", "/quit", "/q"]);

function cmdHelp(_args: string[], _cfg: Config, _sandbox: SbxSandbox, sink: OutputSink): void {
  sink.notice("plain", HELP);
}

function cmdReset(_args: string[], _cfg: Config, _sandbox: SbxSandbox, sink: OutputSink, thread: Thread): void {
  thread.id = crypto.randomUUID().replace(/-/g, "");
  sink.notice("ok", "Started a fresh conversation (thread reset). Sandbox is unchanged.");
}

function cmdSandbox(_args: string[], cfg: Config, sandbox: SbxSandbox, sink: OutputSink): void {
  const target = cfg.cloud ? "cloud" : "local";
  sink.notice("plain", `  name        : ${sandbox.name}`);
  sink.notice("plain", `  id          : ${sandbox.id}`);
  sink.notice("plain", `  target      : ${target} ${shapeSummary(cfg)}`);
  sink.notice("plain", `  ttl         : ${cfg.ttl}`);
  sink.notice("plain", `  working dir : ${sandbox.workingDir}`);
}

async function cmdLs(args: string[], _cfg: Config, sandbox: SbxSandbox, sink: OutputSink): Promise<void> {
  const path = args[0] ?? sandbox.workingDir;
  const listing = await sandbox.ls(path);
  if (listing.error) {
    sink.notice("error", `ls ${path}: ${listing.error}`);
    return;
  }
  const entries = listing.files ?? [];
  if (entries.length === 0) {
    sink.notice("dim", `(empty) ${path}`);
    return;
  }
  sink.notice("plain", `  ${path}`);
  for (const entry of entries) {
    const kind = entry.is_dir ? "dir " : "file";
    const size = entry.size != null ? `  (${entry.size} bytes)` : "";
    sink.notice("plain", `  ${kind} ${entry.path}${size}`);
  }
}

async function cmdRead(args: string[], _cfg: Config, sandbox: SbxSandbox, sink: OutputSink): Promise<void> {
  if (args.length === 0) {
    sink.notice("warn", "usage: /read <sandbox-path>");
    return;
  }
  const path = args[0]!;
  const result = await sandbox.read(path);
  if (result.error || result.content == null) {
    sink.notice("error", `read ${path}: ${result.error ?? "no data"}`);
    return;
  }
  const raw = typeof result.content === "string" ? result.content : Buffer.from(result.content).toString("utf8");
  const lines = typeof result.content === "string" ? (result.totalLines ?? raw.length) : raw.length;
  sink.rule(`${path} (${lines} lines)`);
  sink.notice("plain", raw.replace(/\n+$/, ""));
}

async function cmdDownload(args: string[], cfg: Config, sandbox: SbxSandbox, sink: OutputSink): Promise<void> {
  if (args.length === 0) {
    sink.notice("warn", "usage: /download <sandbox-path> [local-name]");
    return;
  }
  const remote = args[0]!;
  const localName = args[1] ?? basename(remote);
  const destination = join(cfg.downloadDir, localName);
  const [result] = await sandbox.downloadFiles([remote]);
  if (!result || result.error || result.content == null) {
    sink.notice("error", `download ${remote}: ${result?.error ?? "no content"}`);
    return;
  }
  mkdirSync(dirname(destination), { recursive: true });
  writeFileSync(destination, result.content);
  sink.notice("ok", `Saved ${result.content.byteLength} bytes to ${destination}`);
}

async function cmdTtl(_args: string[], cfg: Config, sandbox: SbxSandbox, sink: OutputSink): Promise<void> {
  if (!cfg.cloud) {
    sink.notice("warn", "TTL applies to cloud sandboxes only.");
    return;
  }
  const ttl = await sandbox.ttl();
  sink.notice("plain", `  ${ttl ? safeJson(ttl) : "(no ttl reported)"}`);
}

async function cmdExtend(args: string[], cfg: Config, sandbox: SbxSandbox, sink: OutputSink): Promise<void> {
  if (!cfg.cloud) {
    sink.notice("warn", "TTL applies to cloud sandboxes only.");
    return;
  }
  if (args.length === 0) {
    sink.notice("warn", "usage: /extend <duration>  (e.g. /extend 15m)");
    return;
  }
  const extended = await sandbox.extendTtl(args[0]!);
  sink.notice("ok", `TTL extended: ${extended ? safeJson(extended) : "(done)"}`);
}

function cmdReasoning(args: string[], cfg: Config, _sandbox: SbxSandbox, sink: OutputSink): void {
  if (args.length === 0) {
    sink.notice("plain", `  reasoning display: ${cfg.showReasoning ? "on" : "off"}`);
    return;
  }
  const value = args[0]!.toLowerCase();
  if (["on", "true", "1"].includes(value)) {
    cfg.showReasoning = true;
    sink.notice("ok", "Reasoning display: on");
  } else if (["off", "false", "0"].includes(value)) {
    cfg.showReasoning = false;
    sink.notice("ok", "Reasoning display: off");
  } else {
    sink.notice("warn", "usage: /reasoning [on|off]");
  }
}

function cmdClear(_args: string[], _cfg: Config, _sandbox: SbxSandbox, sink: OutputSink): void {
  sink.clear();
}

export const COMMANDS: Record<string, CommandHandler> = {
  "/help": cmdHelp,
  "/h": cmdHelp,
  "/?": cmdHelp,
  "/reset": cmdReset,
  "/sandbox": cmdSandbox,
  "/ls": cmdLs,
  "/read": cmdRead,
  "/download": cmdDownload,
  "/ttl": cmdTtl,
  "/extend": cmdExtend,
  "/reasoning": cmdReasoning,
  "/clear": cmdClear,
};

/**
 * Run a slash command. Returns `false` when the command asks to exit.
 */
export async function handleCommand(
  line: string,
  cfg: Config,
  sandbox: SbxSandbox,
  sink: OutputSink,
  thread: Thread,
): Promise<boolean> {
  const parts = line.trim().split(/\s+/);
  const command = parts[0]!.toLowerCase();
  if (EXIT_COMMANDS.has(command)) return false;
  const handler = COMMANDS[command];
  if (!handler) {
    sink.notice("warn", `Unknown command '${command}'. Type /help for the list.`);
  } else {
    await handler(parts.slice(1), cfg, sandbox, sink, thread);
  }
  return true;
}

export type { NoticeKind };
