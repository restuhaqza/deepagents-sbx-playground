/**
 * The `--check` pass: validate config, model construction, and `sbx` auth while
 * creating nothing and making no network call.
 */

import { spawnSync } from "node:child_process";
import type { Config } from "./config.ts";
import { cpus, memory } from "./config.ts";
import type { Console } from "./console.ts";
import { buildModel } from "./model.ts";
import { SbxCli } from "./sbx-cli.ts";

export async function runChecks(cfg: Config, console: Console): Promise<number> {
  console.rule("Configuration check (no cloud sandbox is created)");
  let problems = 0;

  if (cfg.envFiles.length > 0) {
    console.ok(`env files loaded: ${cfg.envFiles.join(", ")}`);
  } else {
    console.warn("No .env / .env.local found (using process env + defaults). Copy .env.example to .env.");
  }

  console.line(`  LLM provider : ${cfg.provider}`);
  console.line(`  LLM model    : ${cfg.model}`);
  console.line(`  LLM base url : ${cfg.baseUrl}`);
  const effort = cfg.reasoningEffort ? ` (effort=${cfg.reasoningEffort})` : "";
  console.line(`  thinking     : ${cfg.thinking}${effort}`);
  console.line(`  context win  : ${cfg.contextWindow ? cfg.contextWindow.toLocaleString("en-US") : "unknown"}`);
  console.line(
    `  sandbox      : ${cfg.cloud ? "cloud" : "local"} shape=${cfg.shape} ttl=${cfg.ttl} timeout=${cfg.timeout}s`,
  );

  if (cfg.apiKey) {
    console.ok(`API key found (${cfg.apiKey.slice(0, 6)}\u2026, ${cfg.apiKey.length} chars)`);
  } else {
    console.error(`No API key for provider ${cfg.provider}. Set LLM_API_KEY or DEEPSEEK_API_KEY.`);
    problems += 1;
  }

  try {
    buildModel(cfg);
    console.ok("Model constructed successfully (no network call made).");
  } catch (error) {
    console.error(`Model construction failed: ${error instanceof Error ? error.message : String(error)}`);
    problems += 1;
  }

  console.rule("Docker Sandboxes");
  const cli = new SbxCli({ cloud: cfg.cloud });
  try {
    const version = await cli.version();
    console.ok(version.split("\n")[0] || "sbx present");
  } catch (error) {
    console.error(`'sbx' check failed: ${error instanceof Error ? error.message : String(error)}`);
    problems += 1;
  }

  if (cfg.cloud) {
    try {
      const infos = await cli.list();
      console.ok(`Cloud auth OK; ${infos.length} cloud sandbox(es) exist.`);
    } catch (error) {
      console.warn(
        `Cloud auth/list failed (run \`sbx login\`): ${error instanceof Error ? error.message : String(error)}`,
      );
    }
  }

  console.rule();
  if (problems > 0) {
    console.error(`${problems} problem(s) found.`);
    return 1;
  }
  console.ok("All checks passed. Run without --check to start chatting.");
  return 0;
}

/** Number of cloud sandboxes that currently exist (used by the confirm prompt). */
export function countCloudSandboxes(cloud: boolean): number | undefined {
  if (!cloud) return undefined;
  const result = spawnSync("sbx", ["--cloud", "ls", "--json"], { encoding: "utf8" });
  if (result.status !== 0 || !result.stdout) return undefined;
  try {
    const parsed = JSON.parse(result.stdout) as { sandboxes?: unknown[] };
    return Array.isArray(parsed.sandboxes) ? parsed.sandboxes.length : undefined;
  } catch {
    return undefined;
  }
}

export { cpus, memory };
