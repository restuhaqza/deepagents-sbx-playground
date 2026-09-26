/**
 * Typed helpers over `Bun.env`, matching the Python playground's `_env_*`
 * readers so both versions accept the same `.env` file.
 */

/** Trimmed string, or `fallback` when unset/empty. */
export function envStr(name: string, fallback?: string): string | undefined {
  const value = Bun.env[name];
  if (value === undefined) return fallback;
  const trimmed = value.trim();
  return trimmed || fallback;
}

/** Boolean using the same truthy spellings as the Python side. */
export function envBool(name: string, fallback: boolean): boolean {
  const value = Bun.env[name];
  if (value === undefined) return fallback;
  return ["1", "true", "yes", "on"].includes(value.trim().toLowerCase());
}

/** Parsed integer, or `undefined` when unset or unparseable. */
export function envIntOpt(name: string): number | undefined {
  const value = envStr(name);
  if (value === undefined) return undefined;
  const parsed = Number.parseInt(value, 10);
  return Number.isNaN(parsed) ? undefined : parsed;
}

/** Parsed integer, or `fallback`. */
export function envInt(name: string, fallback: number): number {
  return envIntOpt(name) ?? fallback;
}

/** Parsed float, or `undefined` when unset or unparseable. */
export function envFloat(name: string): number | undefined {
  const value = envStr(name);
  if (value === undefined) return undefined;
  const parsed = Number.parseFloat(value);
  return Number.isNaN(parsed) ? undefined : parsed;
}
