import { describe, expect, it } from "vitest";
import { buildUsageChartPoints } from "./usage-chart";

describe("buildUsageChartPoints", () => {
  it("fills every day of a fixed range that ends today, with a running total", () => {
    const points = buildUsageChartPoints(
      [
        { day: "2026-12-10", count: 2 },
        { day: "2026-12-14", count: 3 },
        { day: "2026-11-01", count: 99 },
      ],
      "1w",
      "2026-12-14",
    );
    expect(points.map((p) => p.day)).toEqual([
      "2026-12-08",
      "2026-12-09",
      "2026-12-10",
      "2026-12-11",
      "2026-12-12",
      "2026-12-13",
      "2026-12-14",
    ]);
    expect(points.map((p) => p.count)).toEqual([0, 0, 2, 0, 0, 0, 3]);
    expect(points.map((p) => p.cumulative)).toEqual([0, 0, 2, 2, 2, 2, 5]);
  });

  it("uses 30 days for 1m and 365 days for 1y", () => {
    expect(buildUsageChartPoints([], "1m", "2026-12-14")).toHaveLength(30);
    const year = buildUsageChartPoints([], "1y", "2026-12-14");
    expect(year).toHaveLength(365);
    expect(year[0]?.day).toBe("2025-12-15");
  });

  it("spans first to last usage day for all time, in day order", () => {
    const points = buildUsageChartPoints(
      [
        { day: "2026-03-03", count: 1 },
        { day: "2026-03-01", count: 4 },
      ],
      "all",
      "2026-12-14",
    );
    expect(points).toEqual([
      { day: "2026-03-01", count: 4, cumulative: 4 },
      { day: "2026-03-02", count: 0, cumulative: 4 },
      { day: "2026-03-03", count: 1, cumulative: 5 },
    ]);
  });

  it("returns no points for all time without usage", () => {
    expect(buildUsageChartPoints([], "all", "2026-12-14")).toEqual([]);
  });

  it("clamps negative counts to zero", () => {
    const points = buildUsageChartPoints([{ day: "2026-12-14", count: -5 }], "1w", "2026-12-14");
    expect(points.at(-1)).toEqual({ day: "2026-12-14", count: 0, cumulative: 0 });
  });
});
