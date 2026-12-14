import { describe, expect, it } from "vitest";
import type { DumpInfo } from "@shared/insights";
import { organizeDumps } from "./use-insights";

const dump = (overrides: Partial<DumpInfo>) => ({ timestamp: "odd", ...overrides }) as DumpInfo;

describe("organizeDumps", () => {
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
