/** Errors raised by the `sbx` CLI wrapper. */

export class SbxError extends Error {
  readonly argv: readonly string[];
  readonly exitCode: number | null;
  readonly output: string;

  constructor(message: string, argv: readonly string[], exitCode: number | null, output: string) {
    super(message);
    this.name = "SbxError";
    this.argv = argv;
    this.exitCode = exitCode;
    this.output = output;
  }
}

export class SbxTimeoutError extends SbxError {
  constructor(message: string, argv: readonly string[], exitCode: number | null, output: string) {
    super(message, argv, exitCode, output);
    this.name = "SbxTimeoutError";
  }
}

/** A `SbxError` caused by the CLI not existing on `PATH`. */
export function isMissingBinary(error: unknown): boolean {
  return error instanceof Error && "code" in error && (error as NodeJS.ErrnoException).code === "ENOENT";
}
