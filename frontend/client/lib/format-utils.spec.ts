import { afterEach, describe, expect, it, vi } from "vitest";
import { formatCount, formatDateTimeValue, formatDateValue, formatPercent } from "@/lib/format-utils";

describe("formatDateValue", () => {
  it("formats date-only strings without timezone drift", () => {
    expect(formatDateValue("2023-04-01")).toBe("Apr 01, 2023");
  });

  // Pinned, because which calendar day an instant falls on is the viewer's
  // local business: an unpinned expectation here fails above UTC+12.
  it("formats datetime strings", () => {
    expect(formatDateValue("2023-04-01T12:34:56Z", "UTC")).toBe("Apr 01, 2023");
  });

  it("renders a datetime in the requested zone, not the ambient one", () => {
    // 22:00Z on the 5th is already the 6th in Auckland and still the 5th in LA.
    const instant = "2026-08-05T22:00:00Z";
    expect(formatDateValue(instant, "Pacific/Auckland")).toBe("Aug 06, 2026");
    expect(formatDateValue(instant, "America/Los_Angeles")).toBe("Aug 05, 2026");
  });

  it("returns an em dash for invalid values", () => {
    expect(formatDateValue("not-a-date")).toBe("—");
  });
});

describe("formatDateTimeValue", () => {
  it("adds the time of day, without seconds", () => {
    expect(formatDateTimeValue("2026-11-03T14:05:09Z", "UTC")).toMatch(/^Nov 03, 2026, 2:05\sPM$/);
  });

  it("shows a dash for a missing or invalid value", () => {
    expect(formatDateTimeValue(null)).toBe("—");
    expect(formatDateTimeValue("not-a-date")).toBe("—");
  });
});

describe("formatCount", () => {
  it("rounds to a whole number with en-US grouping and reads null as 0", () => {
    expect(formatCount(1234.5)).toBe("1,235");
    expect(formatCount(1_000_000)).toBe("1,000,000");
    expect(formatCount(null)).toBe("0");
    expect(formatCount(undefined)).toBe("0");
  });
});

describe("formatPercent", () => {
  it("shows one decimal by default and more when asked", () => {
    expect(formatPercent(12.34)).toBe("12.3%");
    expect(formatPercent(0)).toBe("0.0%");
    expect(formatPercent(97.176, 2)).toBe("97.18%");
  });
});

describe("number formatting for a viewer outside the US", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.resetModules();
  });

  it("uses en-US grouping whatever the viewer's default locale", async () => {
    const RealNumberFormat = Intl.NumberFormat;
    // A German default locale would print 1234.5 as "1.234,5".
    const GermanDefault = function (
      locales?: Intl.LocalesArgument,
      options?: Intl.NumberFormatOptions,
    ) {
      return new RealNumberFormat(locales ?? "de-DE", options);
    } as unknown as typeof Intl.NumberFormat;
    vi.stubGlobal("Intl", { ...Intl, NumberFormat: GermanDefault });
    vi.resetModules();
    const fresh = await import("@/lib/format-utils");
    expect(fresh.formatNumber(1234.5)).toBe("1,234.5");
    expect(fresh.formatCount(1234)).toBe("1,234");
  });
});
