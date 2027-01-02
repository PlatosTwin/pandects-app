import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { describe, expect, it } from "vitest";

const scriptsDir = path.dirname(new URL(import.meta.url).pathname);
const script = path.join(scriptsDir, "compute-csp-script-hashes.mjs");
const hashFile = path.resolve(scriptsDir, "..", "shared", "csp-script-hashes.generated.json");
describe("compute-csp-script-hashes.mjs", () => {
  it("finds the checked-in hash file up to date", () => {
    const result = spawnSync(process.execPath, [script, "--check"], { encoding: "utf8" });
    expect(result.stderr).toBe("");
    expect(result.status).toBe(0);
  });

  it("hashes only the inline JavaScript, never a JSON-LD data block", () => {
    const manifest = JSON.parse(fs.readFileSync(hashFile, "utf8"));
    expect(Object.keys(manifest.byScript).sort()).toEqual(["gtag-bootstrap", "theme-init"]);
    expect(manifest.hashes).toHaveLength(2);
  });

  it("leaves the hash file unchanged in write mode", () => {
    const before = fs.readFileSync(hashFile);
    const result = spawnSync(process.execPath, [script], { encoding: "utf8" });
    const after = fs.readFileSync(hashFile);
    if (!before.equals(after)) fs.writeFileSync(hashFile, before);
    expect(result.status).toBe(0);
    expect(after.equals(before)).toBe(true);
  });
});
