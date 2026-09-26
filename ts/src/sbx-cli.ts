/**
 * Thin, typed wrapper around the `sbx` CLI — the TypeScript counterpart of
 * `deepagents_sbx.CliSbxTransport`.
 *
 * Only the verbs the playground needs are modelled: `create`, `exec`, `cp`
 * (upload/download), `ls --json`, `ttl`, and `rm`. Every invocation runs with
 * `--cloud` when the transport is in cloud mode, and honours the same remote
 * `timeout` wrapper the Python transport uses, so a hung command inside the
 * sandbox is killed on both ends.
 */

import { spawn } from "node:child_process";
import { SbxError, SbxTimeoutError } from "./errors.ts";
export interface CommandResult {
  argv: string[];
  output: string;
  exitCode: number | null;
  truncated: boolean;
}

export interface SandboxInfo {
  id: string;
  name: string;
  status?: string;
  agent?: string;
  raw: Record<string, unknown>;
}

export interface SbxCliOptions {
  binary?: string;
  cloud?: boolean;
  /** Extra environment for the child process. */
  env?: Record<string, string>;
  /** Wrap commands in the sandbox's coreutils `timeout` (default true). */
  remoteTimeout?: boolean;
  /** Grace window, in seconds, after the remote timeout before killing the host. */
  remoteKillAfter?: number;
  /** Maximum bytes of stdout/stderr kept per invocation. */
  maxOutputBytes?: number;
}

const DEFAULT_MAX_OUTPUT_BYTES = 512_000;
const TIMEOUT_EXIT_CODE = 124;

export class SbxCli {
  readonly binary: string;
  readonly cloud: boolean;
  private readonly extraEnv: Record<string, string> | undefined;
  private readonly remoteTimeout: boolean;
  private readonly remoteKillAfter: number;
  private readonly maxOutputBytes: number;

  constructor(options: SbxCliOptions = {}) {
    this.binary = options.binary ?? "sbx";
    this.cloud = options.cloud ?? false;
    this.extraEnv = options.env;
    this.remoteTimeout = options.remoteTimeout ?? true;
    this.remoteKillAfter = options.remoteKillAfter ?? 5;
    this.maxOutputBytes = options.maxOutputBytes ?? DEFAULT_MAX_OUTPUT_BYTES;
  }

  private baseArgs(): string[] {
    return this.cloud ? ["--cloud"] : [];
  }

  /** Argv prefix that wraps a command in the sandbox's `timeout(1)`. */
  private timeoutPrefix(timeout: number | undefined): string[] {
    if (!this.remoteTimeout || timeout === undefined || timeout <= 0) return [];
    const killAfter = Math.max(1, this.remoteKillAfter);
    return ["timeout", "-k", `${killAfter}s`, `${Math.trunc(timeout)}s`];
  }

  /** Run `sbx` with `args`, capturing combined output. */
  private run(args: string[], timeoutSeconds?: number): Promise<CommandResult> {
    const argv = [this.binary, ...this.baseArgs(), ...args];
    const child = spawn(this.binary, [...this.baseArgs(), ...args], {
      env: { ...Bun.env, ...this.extraEnv },
      stdio: ["ignore", "pipe", "pipe"],
    });

    return new Promise<CommandResult>((resolve, reject) => {
      const chunks: Buffer[] = [];
      let size = 0;
      let truncated = false;
      let settled = false;
      let timer: ReturnType<typeof setTimeout> | undefined;

      const collect = (chunk: Buffer): void => {
        if (size >= this.maxOutputBytes) {
          truncated = true;
          return;
        }
        const remaining = this.maxOutputBytes - size;
        const slice = chunk.byteLength > remaining ? chunk.subarray(0, remaining) : chunk;
        chunks.push(slice);
        size += slice.byteLength;
        if (chunk.byteLength > remaining) truncated = true;
      };

      child.stdout?.on("data", collect);
      child.stderr?.on("data", collect);

      const finish = (result: CommandResult): void => {
        if (settled) return;
        settled = true;
        if (timer) clearTimeout(timer);
        resolve(result);
      };

      const fail = (error: Error): void => {
        if (settled) return;
        settled = true;
        if (timer) clearTimeout(timer);
        reject(error);
      };

      if (timeoutSeconds !== undefined && timeoutSeconds > 0) {
        timer = setTimeout(() => {
          child.kill("SIGKILL");
          fail(
            new SbxTimeoutError(
              `\`${argv.join(" ")}\` timed out after ${timeoutSeconds}s on the host.`,
              argv,
              null,
              "",
            ),
          );
        }, timeoutSeconds * 1000);
      }

      child.on("error", (error: NodeJS.ErrnoException) => {
        if (error.code === "ENOENT") {
          fail(
            new SbxError(
              `Could not find the '${this.binary}' CLI on PATH. Install Docker Sandboxes and run \`sbx login\`.`,
              argv,
              null,
              "",
            ),
          );
          return;
        }
        fail(error);
      });

      child.on("close", (code) => {
        finish({
          argv,
          output: Buffer.concat(chunks).toString("utf8"),
          exitCode: code,
          truncated,
        });
      });
    });
  }

  /** Run and throw on a non-zero exit. */
  private async check(result: CommandResult): Promise<CommandResult> {
    if (result.exitCode === 0) return result;
    throw new SbxError(
      `\`${result.argv.join(" ")}\` exited with code ${result.exitCode}.\n${result.output.trim()}`,
      result.argv,
      result.exitCode,
      result.output,
    );
  }

  async version(): Promise<string> {
    const result = await this.run(["version"]);
    return result.output.trim();
  }

  async list(): Promise<SandboxInfo[]> {
    const result = await this.check(await this.run(["ls", "--json"]));
    return parseSandboxList(result.output);
  }

  async create(options: {
    name: string;
    agent: string;
    cpus?: number;
    memory?: string;
    ttl?: string;
    onTimeout?: string;
  }): Promise<CommandResult> {
    const args = ["create", "--name", options.name];
    if (this.cloud) {
      if (options.cpus) args.push("--cpus", String(Math.trunc(options.cpus)));
      if (options.memory) args.push("--memory", options.memory);
      if (options.ttl) args.push("--ttl", options.ttl);
      if (options.onTimeout) args.push("--on-timeout", options.onTimeout);
    }
    args.push(options.agent);
    return this.check(await this.run(args, 600));
  }

  async exec(sandbox: string, command: string, timeout?: number): Promise<CommandResult> {
    const prefix = this.timeoutPrefix(timeout);
    const hostTimeout =
      prefix.length && timeout !== undefined ? timeout + Math.max(1, this.remoteKillAfter) + 1 : timeout;
    let result: CommandResult;
    try {
      result = await this.run(["exec", sandbox, ...prefix, "sh", "-c", command], hostTimeout);
    } catch (error) {
      if (error instanceof SbxTimeoutError) {
        throw new SbxTimeoutError(
          `Command timed out after ${timeout}s inside sandbox ${sandbox}.`,
          error.argv,
          null,
          error.output,
        );
      }
      throw error;
    }
    if (result.exitCode === TIMEOUT_EXIT_CODE && prefix.length) {
      throw new SbxTimeoutError(
        `Command timed out after ${timeout}s inside sandbox ${sandbox}.`,
        result.argv,
        TIMEOUT_EXIT_CODE,
        result.output,
      );
    }
    return result;
  }

  async upload(sandbox: string, localPath: string, remotePath: string): Promise<CommandResult> {
    return this.check(await this.run(["cp", localPath, `${sandbox}:${remotePath}`]));
  }

  async download(sandbox: string, remotePath: string, localPath: string): Promise<CommandResult> {
    return this.check(await this.run(["cp", `${sandbox}:${remotePath}`, localPath]));
  }

  async ttl(sandbox: string): Promise<Record<string, unknown> | undefined> {
    const result = await this.run(["ttl", "--json", sandbox]);
    if (result.exitCode !== 0) return undefined;
    return parseJsonRecord(result.output);
  }

  async extendTtl(sandbox: string, duration: string): Promise<Record<string, unknown> | undefined> {
    const prefixed = duration.startsWith("+") ? duration : `+${duration}`;
    const result = await this.check(await this.run(["ttl", prefixed, sandbox, "--json"]));
    return parseJsonRecord(result.output);
  }

  async remove(sandbox: string): Promise<CommandResult> {
    return this.check(await this.run(["rm", "--force", sandbox], 120));
  }
}

/** Parse `sbx ls --json`, tolerating both object-wrapped and bare-array shapes. */
export function parseSandboxList(output: string): SandboxInfo[] {
  const parsed = parseJsonValue(output);
  const rows = Array.isArray(parsed)
    ? parsed
    : parsed && typeof parsed === "object" && Array.isArray((parsed as { sandboxes?: unknown }).sandboxes)
      ? (parsed as { sandboxes: unknown[] }).sandboxes
      : [];
  const infos: SandboxInfo[] = [];
  for (const row of rows) {
    if (!row || typeof row !== "object") continue;
    const record = row as Record<string, unknown>;
    const id = String(record.id ?? record.sandbox_id ?? "");
    const name = String(record.name ?? "");
    if (!id && !name) continue;
    const info: SandboxInfo = { id: id || name, name: name || id, raw: record };
    if (record.status != null) info.status = String(record.status);
    if (record.agent != null) info.agent = String(record.agent);
    infos.push(info);
  }
  return infos;
}

function parseJsonValue(output: string): unknown {
  const start = output.indexOf("{");
  const arrayStart = output.indexOf("[");
  const from = start === -1 ? arrayStart : arrayStart === -1 ? start : Math.min(start, arrayStart);
  if (from === -1) return undefined;
  try {
    return JSON.parse(output.slice(from));
  } catch {
    return undefined;
  }
}

function parseJsonRecord(output: string): Record<string, unknown> | undefined {
  const value = parseJsonValue(output);
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : undefined;
}
