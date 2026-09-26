/** Offline tests for the `sbx` CLI wrapper's parsing helpers. */

import { describe, expect, test } from "bun:test";
import { parseSandboxList, SbxCli } from "../src/sbx-cli.ts";

describe("parseSandboxList", () => {
  test("handles the object-wrapped shape", () => {
    const infos = parseSandboxList(
      JSON.stringify({ sandboxes: [{ id: "sbx_1", name: "one", status: "running", agent: "shell" }] }),
    );
    expect(infos).toHaveLength(1);
    expect(infos[0]).toMatchObject({ id: "sbx_1", name: "one", status: "running", agent: "shell" });
  });

  test("handles a bare array", () => {
    const infos = parseSandboxList(JSON.stringify([{ id: "sbx_2", name: "two" }]));
    expect(infos[0]?.name).toBe("two");
  });

  test("ignores banner noise before the JSON", () => {
    const infos = parseSandboxList('warning: something\n{"sandboxes":[{"id":"sbx_3","name":"three"}]}');
    expect(infos[0]?.id).toBe("sbx_3");
  });

  test("returns an empty list for junk", () => {
    expect(parseSandboxList("not json")).toEqual([]);
    expect(parseSandboxList('{"sandboxes":[]}')).toEqual([]);
  });
});

describe("SbxCli argv handling", () => {
  test("rejects an unknown binary with a helpful error", async () => {
    const cli = new SbxCli({ binary: "sbx-does-not-exist-xyz" });
    await expect(cli.version()).rejects.toThrow(/Could not find the 'sbx-does-not-exist-xyz' CLI/);
  });

  test("cloud mode is recorded on the instance", () => {
    expect(new SbxCli({ cloud: true }).cloud).toBe(true);
    expect(new SbxCli({}).cloud).toBe(false);
  });
});
