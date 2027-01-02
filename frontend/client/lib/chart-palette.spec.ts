import { describe, expect, it } from "vitest";

import { SOURCE_SPLIT_LAST_DMA_YEAR, spansSourceSplit } from "./chart-palette";

describe("spansSourceSplit", () => {
  it("is true only when the years run from 2020 or earlier to 2021 or later", () => {
    expect(SOURCE_SPLIT_LAST_DMA_YEAR).toBe(2020);
    expect(spansSourceSplit({ minYear: 2020, maxYear: 2021 })).toBe(true);
    expect(spansSourceSplit({ minYear: 2000, maxYear: 2025 })).toBe(true);
    expect(spansSourceSplit({ minYear: 2021, maxYear: 2025 })).toBe(false);
    expect(spansSourceSplit({ minYear: 2000, maxYear: 2020 })).toBe(false);
    expect(spansSourceSplit(null)).toBe(false);
  });
});
