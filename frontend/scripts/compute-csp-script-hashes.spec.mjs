import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { describe, expect, it } from "vitest";

const scriptsDir = path.dirname(new URL(import.meta.url).pathname);
const script = path.join(scriptsDir, "compute-csp-script-hashes.mjs");
const hashFile = path.resolve(scriptsDir, "..", "shared", "csp-script-hashes.generated.json");
const localEnv = { ...process.env, PUBLIC_ORIGIN: "http://localhost:8080" };

describe("compute-csp-script-hashes.mjs", () => {
  it("ignores PUBLIC_ORIGIN in --check mode", () => {
    const result = spawnSync(process.execPath, [script, "--check"], { env: localEnv, encoding: "utf8" });
    expect(result.stderr).toBe("");
    expect(result.status).toBe(0);
  });

  it("ignores PUBLIC_ORIGIN in write mode", () => {
    const before = fs.readFileSync(hashFile);
    const result = spawnSync(process.execPath, [script], { env: localEnv, encoding: "utf8" });
    const after = fs.readFileSync(hashFile);
    if (!before.equals(after)) fs.writeFileSync(hashFile, before);
    expect(result.status).toBe(0);
    expect(after.equals(before)).toBe(true);
  });
});
