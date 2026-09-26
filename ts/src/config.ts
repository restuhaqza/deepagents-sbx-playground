/**
 * Runtime configuration: `.env` + CLI flags, resolved with the same rules,
 * env-var names, and defaults as the Python playground so the two can be run
 * interchangeably against the same `.env`.
 */

import { readFileSync } from "node:fs";
import { basename } from "node:path";
import { envBool, envFloat, envInt, envIntOpt, envStr } from "./env.ts";

export const DEFAULT_WORKING_DIR = "/home/agent/workspace";

/** Cloud shapes -> [vCPUs, MiB]. Mirrors `deepagents_sbx.CLOUD_SHAPES`. */
export const CLOUD_SHAPES: Record<string, [number, number]> = {
  micro: [1, 2048],
  small: [2, 4096],
  medium: [4, 8192],
  large: [8, 16384],
  xl: [16, 32768],
};

export const PROVIDER_DEFAULTS: Record<string, { model: string; baseUrl: string }> = {
  deepseek: { model: "deepseek-flash", baseUrl: "https://api.deepseek.com" },
  openai: { model: "gpt-4.1-mini", baseUrl: "https://api.openai.com/v1" },
};

export const PROVIDER_KEY_ENV: Record<string, string[]> = {
  deepseek: ["LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"],
  openai: ["LLM_API_KEY", "OPENAI_API_KEY"],
};

const CONTEXT_WINDOWS: Record<string, number> = {
  "deepseek-flash": 1_000_000,
  "deepseek-v4-flash": 1_000_000,
  "deepseek-v4.1-flash": 1_000_000,
  "deepseek-v4-pro": 1_000_000,
  "deepseek-chat": 128_000,
  "deepseek-reasoner": 128_000,
};

/**
 * Best-effort context window for `model`, or `undefined` when unknown.
 * Handles gateway-prefixed names (`cmc/deepseek/deepseek-v4.1-flash`).
 */
export function guessContextWindow(model: string): number | undefined {
  const key = model.trim().toLowerCase();
  if (key in CONTEXT_WINDOWS) return CONTEXT_WINDOWS[key];
  const tail = key.split("/").pop() ?? key;
  if (tail in CONTEXT_WINDOWS) return CONTEXT_WINDOWS[tail];
  if (key.includes("deepseek")) return 1_000_000;
  return undefined;
}

export const DEFAULT_SYSTEM_PROMPT = `You are a coding agent running inside a disposable Docker Cloud Sandbox microVM.

- Every tool you have (execute, read_file, write_file, edit_file, ls, glob,
  grep) operates INSIDE the sandbox at {workdir} -- never on the user's host.
- Work in small, verifiable steps: inspect first, change one thing, then run a
  command or read the file back to prove it worked.
- After a change, state the exact sandbox path you touched and the command you
  used to verify it.
- Prefer python3 or bun for scratch work. Keep shell commands non-interactive
  and bounded (avoid commands that never exit).
- Be concise. The user reads this in a terminal.`;

export const HELP = `Commands:
  /help                 show this help
  /exit, /quit          leave (removes the sandbox unless --keep)
  /reset                start a fresh conversation (keeps the sandbox)
  /sandbox              show sandbox name/id/shape/TTL/working dir
  /ls [path]            list files inside the sandbox
  /read <path>          print a file from the sandbox
  /download <path> [as] copy a sandbox file to the local download dir
  /ttl                  show the cloud sandbox TTL/expiration
  /extend <duration>    extend the TTL (e.g. /extend 15m)
  /reasoning [on|off]   toggle streaming the model's reasoning
  /clear                clear the terminal (keeps the conversation)
  /exit                 leave

Anything else is sent to the agent as a request.`;

export interface Config {
  // LLM
  provider: string;
  model: string;
  apiKey: string | undefined;
  baseUrl: string;
  temperature: number | undefined;
  reasoningEffort: string | undefined;
  thinking: string;
  contextWindow: number | undefined;
  // agent
  systemPrompt: string;
  recursionLimit: number;
  showReasoning: boolean;
  showMetrics: boolean;
  renderMarkdown: boolean;
  // sandbox
  cloud: boolean;
  shape: string;
  ttl: string;
  timeout: number;
  agent: string;
  name: string;
  keep: boolean;
  yes: boolean;
  // ui
  noColor: boolean;
  downloadDir: string;
  envFiles: string[];
}

export interface ConfigDeps {
  /** Overridable for tests; defaults to `Bun.env`. */
  env?: Record<string, string | undefined>;
  /** Overridable for tests; defaults to `crypto.randomUUID`. */
  randomId?: () => string;
}

/** Effective env: an explicit override map, else `Bun.env`. */
function reader(deps: ConfigDeps) {
  return {
    str: (name: string, fallback?: string): string | undefined =>
      deps.env ? envStrFrom(deps.env, name, fallback) : envStr(name, fallback),
    bool: (name: string, fallback: boolean): boolean =>
      deps.env ? envBoolFrom(deps.env, name, fallback) : envBool(name, fallback),
    int: (name: string, fallback: number): number =>
      deps.env ? (envIntOptFrom(deps.env, name) ?? fallback) : envInt(name, fallback),
    intOpt: (name: string): number | undefined => (deps.env ? envIntOptFrom(deps.env, name) : envIntOpt(name)),
    float: (name: string): number | undefined => (deps.env ? envFloatFrom(deps.env, name) : envFloat(name)),
  };
}

/** Env readers that work on an injected map instead of the global `Bun.env`. */
function envStrFrom(source: Record<string, string | undefined>, name: string, fallback?: string): string | undefined {
  const value = source[name];
  if (value === undefined) return fallback;
  const trimmed = value.trim();
  return trimmed || fallback;
}
function envBoolFrom(source: Record<string, string | undefined>, name: string, fallback: boolean): boolean {
  const value = source[name];
  if (value === undefined) return fallback;
  return ["1", "true", "yes", "on"].includes(value.trim().toLowerCase());
}
function envIntOptFrom(source: Record<string, string | undefined>, name: string): number | undefined {
  const value = envStrFrom(source, name);
  if (value === undefined) return undefined;
  const parsed = Number.parseInt(value, 10);
  return Number.isNaN(parsed) ? undefined : parsed;
}
function envFloatFrom(source: Record<string, string | undefined>, name: string): number | undefined {
  const value = envStrFrom(source, name);
  if (value === undefined) return undefined;
  const parsed = Number.parseFloat(value);
  return Number.isNaN(parsed) ? undefined : parsed;
}

/** Subset of parsed CLI flags that feed into {@link buildConfig}. */
export interface CliFlags {
  provider?: string;
  model?: string;
  baseUrl?: string;
  apiKey?: string;
  temperature?: number;
  thinking?: string;
  reasoningEffort?: string;
  contextWindow?: number;
  showReasoning?: boolean;
  noMetrics?: boolean;
  noMarkdown?: boolean;
  systemPrompt?: string;
  systemPromptFile?: string;
  recursionLimit?: number;
  shape?: string;
  ttl?: string;
  timeout?: number;
  name?: string;
  agentImage?: string;
  local?: boolean;
  keep?: boolean;
  yes?: boolean;
  noColor?: boolean;
  downloadDir?: string;
}

/** Build the resolved config. Throws `Error` on invalid provider/shape. */
export function buildConfig(flags: CliFlags, envFiles: string[], deps: ConfigDeps = {}): Config {
  const read = reader(deps);
  const randomId = deps.randomId ?? (() => crypto.randomUUID().replace(/-/g, "").slice(0, 8));

  const provider = (flags.provider ?? read.str("LLM_PROVIDER", "deepseek") ?? "deepseek").toLowerCase();
  const providerDefaults = PROVIDER_DEFAULTS[provider];
  if (!providerDefaults) {
    throw new Error(
      `Unsupported LLM_PROVIDER=${provider}; choose from ${Object.keys(PROVIDER_DEFAULTS).sort().join(", ")}.`,
    );
  }

  let apiKey = flags.apiKey;
  if (!apiKey) {
    for (const name of PROVIDER_KEY_ENV[provider] ?? []) {
      apiKey = read.str(name);
      if (apiKey) break;
    }
  }

  const model = flags.model ?? read.str("LLM_MODEL", providerDefaults.model) ?? providerDefaults.model;
  const baseUrl = flags.baseUrl ?? read.str("LLM_BASE_URL", providerDefaults.baseUrl) ?? providerDefaults.baseUrl;

  const shape = flags.shape ?? read.str("SBX_SHAPE", "micro") ?? "micro";
  if (!(shape in CLOUD_SHAPES)) {
    throw new Error(`Unknown SBX_SHAPE=${shape}; choose from ${Object.keys(CLOUD_SHAPES).sort().join(", ")}.`);
  }

  let systemPrompt = flags.systemPrompt ?? "";
  if (flags.systemPromptFile) {
    systemPrompt = readFileSync(flags.systemPromptFile, "utf8");
  }
  if (!systemPrompt) systemPrompt = read.str("AGENT_SYSTEM_PROMPT", "") ?? "";

  const contextWindow = flags.contextWindow ?? read.intOpt("LLM_CONTEXT_WINDOW") ?? guessContextWindow(model);

  return {
    provider,
    model,
    apiKey,
    baseUrl,
    temperature: flags.temperature ?? read.float("LLM_TEMPERATURE"),
    reasoningEffort: flags.reasoningEffort ?? read.str("LLM_REASONING_EFFORT"),
    thinking: (flags.thinking ?? read.str("LLM_THINKING", "enabled") ?? "enabled").toLowerCase(),
    contextWindow,
    systemPrompt,
    recursionLimit: flags.recursionLimit ?? read.int("AGENT_RECURSION_LIMIT", 60),
    showReasoning: Boolean(flags.showReasoning) || read.bool("AGENT_SHOW_REASONING", false),
    showMetrics: !flags.noMetrics && read.bool("AGENT_SHOW_METRICS", true),
    renderMarkdown: !flags.noMarkdown && read.bool("RENDER_MARKDOWN", true),
    cloud: !flags.local && read.bool("SBX_CLOUD", true),
    shape,
    ttl: flags.ttl ?? read.str("SBX_TTL", "30m") ?? "30m",
    timeout: flags.timeout ?? read.int("SBX_TIMEOUT", 120),
    agent: flags.agentImage ?? read.str("SBX_AGENT", "shell") ?? "shell",
    name: flags.name ?? read.str("SBX_NAME") ?? `chat-playground-${randomId()}`,
    keep: Boolean(flags.keep) || read.bool("SBX_KEEP", false),
    yes: Boolean(flags.yes) || read.bool("SBX_YES", false),
    noColor: Boolean(flags.noColor) || read.bool("NO_COLOR", false),
    downloadDir: flags.downloadDir ?? read.str("DOWNLOAD_DIR", "sandbox-downloads") ?? "sandbox-downloads",
    envFiles,
  };
}

export function cpus(cfg: Config): number {
  return CLOUD_SHAPES[cfg.shape]?.[0] ?? 1;
}

export function memory(cfg: Config): string {
  return `${CLOUD_SHAPES[cfg.shape]?.[1] ?? 2048}m`;
}

export function resolvedSystemPrompt(cfg: Config): string {
  const base = DEFAULT_SYSTEM_PROMPT.replace("{workdir}", DEFAULT_WORKING_DIR);
  const extra = cfg.systemPrompt.trim();
  return extra ? `${base}\n${extra}` : base;
}

/** Human label for the `/download` default file name. */
export function remoteBasename(path: string): string {
  return basename(path);
}

/** Format bytes as a compact size for listings. */
export function shapeSummary(cfg: Config): string {
  return `${cfg.shape} (${cpus(cfg)} vCPU / ${memory(cfg)})`;
}
