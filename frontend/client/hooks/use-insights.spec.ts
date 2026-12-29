import { describe, expect, it } from "vitest";
import type { DumpInfo } from "@shared/insights";
import { organizeDumps } from "./use-insights";

const dump = (overrides: Partial<DumpInfo>) => ({ timestamp: "odd", ...overrides }) as DumpInfo;

describe("organizeDumps", () => {
  it("hides partial public uploads from both download views, including cached lists", () => {
    const complete = dump({
      timestamp: "public_2026-12-26_21-31-56",
      sql: "/dated.sql.gz",
      sha256_url: "/dated.sql.gz.sha256",
      manifest: "/dated.sql.gz.manifest.json",
    });
    const latest = dump({ timestamp: "latest", sql: "/latest.sql.gz" });
    const legacy = dump({ timestamp: "2025-12-01", sql: "/old.sql.gz", manifest: "/old.json" });
    const { dumps } = organizeDumps([
      { ...complete, sql: null },
      { ...complete, sha256_url: null },
      { ...complete, manifest: null },
      dump({ timestamp: "public_2027-01-01_12-00-00", sql: "/new.sql.gz" }),
      complete, latest, legacy,
    ]);
    expect(dumps).toEqual([latest, complete, legacy]);
  });

  it("takes the checksum and SQL link from the latest dump", () => {
    const result = organizeDumps([
      dump({ timestamp: "public_2026-09-09", sha256: "old", sql: "old.sql" }),
      dump({ timestamp: "latest", sha256: "abc", sql: "latest.sql" }),
    ]);
    expect(result.latestSha256).toBe("abc");
    expect(result.latestSqlUrl).toBe("latest.sql");
    expect(result.dumps[0].timestamp).toBe("latest");
  });

  it("gives null when there is no latest dump or its fields are empty", () => {
    expect(organizeDumps([dump({ timestamp: "public_2026-09-09", sha256: "x" })])).toMatchObject({
      latestSha256: null,
      latestSqlUrl: null,
    });
    expect(organizeDumps([dump({ timestamp: "latest", sha256: "", sql: "" })])).toMatchObject({
      latestSha256: null,
      latestSqlUrl: null,
    });
    expect(organizeDumps([])).toEqual({ dumps: [], latestSha256: null, latestSqlUrl: null });
  });

  it("keeps API order for dumps of equal rank and does not change its input", () => {
    const input = [dump({ timestamp: "b", sql: "1" }), dump({ timestamp: "a", sql: "2" })];
    const { dumps } = organizeDumps(input);
    expect(dumps.map((d) => d.sql)).toEqual(["1", "2"]);
    expect(dumps).not.toBe(input);
  });
});
