/**
 * A Deep Agents sandbox backend whose tools run inside a Docker Cloud Sandbox.
 *
 * `deepagents` JS ships `BaseSandbox`, which already implements the filesystem
 * tools (`ls`, `read_file`, `write_file`, `edit_file`, `delete`, `glob`, `grep`)
 * on top of three primitives. This class supplies those primitives through the
 * `sbx` CLI, so it is the TypeScript twin of `deepagents_sbx.SbxSandbox`:
 *
 * - {@link execute}        — `sbx exec`
 * - {@link uploadFiles}    — write local temp files, then `sbx cp` each one
 * - {@link downloadFiles}  — `sbx cp` each remote path to a local temp file
 *
 * The sandbox is created on construction (unless a `name` is given for an
 * existing one) and removed on {@link close} unless `keep` is set.
 */

import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExecuteResponse, FileDownloadResponse, FileOperationError, FileUploadResponse } from "deepagents";
import { BaseSandbox } from "deepagents";
import { SbxError } from "./errors.ts";
import type { SbxCli } from "./sbx-cli.ts";

export const DEFAULT_SANDBOX_WORKDIR = "/home/agent/workspace";

export interface SbxSandboxOptions {
  /** Display name for the sandbox (also used by `sbx cp`/`exec`). */
  name: string;
  cli: SbxCli;
  agent?: string;
  cpus?: number;
  memory?: string;
  ttl?: string;
  onTimeout?: string;
  /** Per-command timeout, in seconds. */
  timeout?: number;
  /** Remove the sandbox on {@link close} (default true). */
  autoRemove?: boolean;
  /** Create the sandbox now (default true). */
  autoCreate?: boolean;
}

export class SbxSandbox extends BaseSandbox {
  readonly id: string;
  readonly name: string;
  readonly workingDir = DEFAULT_SANDBOX_WORKDIR;
  readonly cloud: boolean;

  private readonly cli: SbxCli;
  private readonly agent: string;
  private readonly timeout: number;
  private readonly autoRemove: boolean;
  private readonly createOptions: { cpus?: number; memory?: string; ttl?: string; onTimeout?: string };
  private closed = false;

  constructor(options: SbxSandboxOptions) {
    super();
    this.name = options.name;
    this.id = options.name;
    this.cli = options.cli;
    this.cloud = options.cli.cloud;
    this.agent = options.agent ?? "shell";
    this.timeout = options.timeout ?? 120;
    this.autoRemove = options.autoRemove ?? true;
    this.createOptions = {
      cpus: options.cpus,
      memory: options.memory,
      ttl: options.ttl,
      onTimeout: options.onTimeout,
    };
  }

  /** Create the sandbox, then return it. */
  static async create(options: SbxSandboxOptions): Promise<SbxSandbox> {
    const sandbox = new SbxSandbox(options);
    await sandbox.start();
    return sandbox;
  }

  /** Create the underlying sandbox via `sbx create`. Idempotent. */
  async start(): Promise<void> {
    await this.cli.create({
      name: this.name,
      agent: this.agent,
      ...(this.cli.cloud
        ? {
            cpus: this.createOptions.cpus,
            memory: this.createOptions.memory,
            ttl: this.createOptions.ttl,
            onTimeout: this.createOptions.onTimeout,
          }
        : {}),
    });
  }

  /** The sandbox's cloud TTL, or `undefined` for local sandboxes. */
  async ttl(): Promise<Record<string, unknown> | undefined> {
    if (!this.cli.cloud) return undefined;
    return this.cli.ttl(this.name);
  }

  /** Extend the cloud TTL by `duration` (e.g. `15m`). */
  async extendTtl(duration: string): Promise<Record<string, unknown> | undefined> {
    if (!this.cli.cloud) return undefined;
    return this.cli.extendTtl(this.name, duration);
  }

  /** Remove the sandbox unless `autoRemove` is off. Safe to call twice. */
  async close(): Promise<void> {
    if (this.closed || !this.autoRemove) {
      this.closed = true;
      return;
    }
    this.closed = true;
    await this.cli.remove(this.name);
  }

  // -- BaseSandbox primitives ------------------------------------------

  async execute(command: string): Promise<ExecuteResponse> {
    try {
      const result = await this.cli.exec(this.name, command, this.timeout);
      return { output: result.output, exitCode: result.exitCode, truncated: result.truncated };
    } catch (error) {
      if (error instanceof SbxError) {
        return { output: error.output || error.message, exitCode: error.exitCode, truncated: false };
      }
      throw error;
    }
  }

  async uploadFiles(files: Array<[string, Uint8Array]>): Promise<FileUploadResponse[]> {
    const staging = mkdtempSync(join(tmpdir(), "sbx-upload-"));
    const responses: FileUploadResponse[] = [];
    try {
      for (const [index, [remotePath, content]] of files.entries()) {
        const local = join(staging, `f${index}`);
        try {
          writeFileSync(local, content);
          await this.cli.upload(this.name, local, remotePath);
          responses.push({ path: remotePath, error: null });
        } catch (error) {
          responses.push({ path: remotePath, error: classifyFileError(error) });
        }
      }
    } finally {
      rmSync(staging, { recursive: true, force: true });
    }
    return responses;
  }

  async downloadFiles(paths: string[]): Promise<FileDownloadResponse[]> {
    const staging = mkdtempSync(join(tmpdir(), "sbx-download-"));
    const responses: FileDownloadResponse[] = [];
    try {
      for (const [index, remotePath] of paths.entries()) {
        const local = join(staging, `f${index}`);
        try {
          await this.cli.download(this.name, remotePath, local);
          responses.push({ path: remotePath, content: new Uint8Array(readFileSync(local)), error: null });
        } catch (error) {
          responses.push({ path: remotePath, content: null, error: classifyFileError(error) });
        }
      }
    } finally {
      rmSync(staging, { recursive: true, force: true });
    }
    return responses;
  }
}

/**
 * Map an `sbx` failure onto the protocol's standardized error codes, which is
 * all the protocol allows us to report back.
 */
function classifyFileError(error: unknown): FileOperationError {
  const message = error instanceof Error ? error.message.toLowerCase() : String(error).toLowerCase();
  if (message.includes("no such file") || message.includes("not found") || message.includes("does not exist"))
    return "file_not_found";
  if (message.includes("permission") || message.includes("denied")) return "permission_denied";
  if (message.includes("is a directory")) return "is_directory";
  return "invalid_path";
}
