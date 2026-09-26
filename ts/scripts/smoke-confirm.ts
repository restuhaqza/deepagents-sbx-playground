/**
 * Manual check that the billable-creation prompt actually resolves.
 *
 * Runs the real entrypoint and asserts it exits instead of hanging, using
 * `script(1)` for a pseudo-TTY. Run with:  bun run scripts/smoke-confirm.ts
 *
 * Kept as a shell pipeline because macOS `script(1)` insists on a terminal on
 * its stdin, which a spawned pipe is not.
 */

import { readFileSync, rmSync } from "node:fs";
import { join } from "node:path";

const root = join(import.meta.dir, "..");
const transcriptPath = "/tmp/sbx-confirm-transcript.log";

rmSync(transcriptPath, { force: true });

const child = Bun.spawn({
  cmd: [
    "bash",
    "-c",
    `printf 'n\\n' | script -q '${transcriptPath}' bun run src/index.ts --local`,
  ],
  cwd: root,
  env: { ...Bun.env, LLM_API_KEY: "sk-not-used" },
  stdin: "ignore",
  stdout: "ignore",
  stderr: "ignore",
});

const result = await Promise.race([child.exited, Bun.sleep(10_000).then(() => "timeout" as const)]);
const transcript = (() => {
  try {
    return readFileSync(transcriptPath, "utf8");
  } catch {
    return "";
  }
})();
const clean = transcript.replace(/\u001b\[[0-9;?]*[a-zA-Z]/g, "");

console.log("----- transcript -----");
console.log(
  clean
    .replace(/\r/g, "\n")
    .split("\n")
    .map((line) => line.replace(/\uFFFD/g, "-").trim())
    .filter(Boolean)
    .join("\n"),
);
console.log("----- result -----");

if (result === "timeout" || !clean.includes("Aborted")) {
  console.error("FAIL: the prompt did not resolve cleanly (still hanging or no abort).");
  child.kill();
  process.exit(1);
}
console.log(`OK: exited with code ${result} after answering the prompt.`);
