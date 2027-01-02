import { describe, expect, it } from "vitest";
import { formatTooltipValue } from "./chart";

describe("formatTooltipValue", () => {
  it("prints numbers, strings and ranges with en-US grouping", () => {
    expect(formatTooltipValue(1234.5)).toBe("1,234.5");
    expect(formatTooltipValue("n/a")).toBe("n/a");
    expect(formatTooltipValue([1000, 2500])).toBe("1,000,2,500");
  });
});
