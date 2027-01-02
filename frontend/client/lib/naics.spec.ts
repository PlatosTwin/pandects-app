import { describe, expect, it } from "vitest";

import { formatIndustry, formatIndustryOption } from "@/lib/naics";

describe("formatIndustry", () => {
  it("shows the server label with the code", () => {
    expect(formatIndustry("62", "Health Care and Social Assistance")).toBe(
      "Health Care and Social Assistance (62)",
    );
    expect(formatIndustry(" 621 ", "Ambulatory Health Care Services")).toBe(
      "Ambulatory Health Care Services (621)",
    );
  });

  it("falls back to the raw value when there is no label", () => {
    expect(formatIndustry("99", null)).toBe("99");
    expect(formatIndustry("Pharmaceuticals", undefined)).toBe("Pharmaceuticals");
  });

  it("returns null for empty values", () => {
    expect(formatIndustry("", "Anything")).toBeNull();
    expect(formatIndustry(null, null)).toBeNull();
    expect(formatIndustry(undefined, null)).toBeNull();
  });
});

describe("formatIndustryOption", () => {
  it("tells the codes of a split sector apart and keeps the code", () => {
    const choices = ["31", "32", "33"].map((code) => formatIndustryOption(code, "Manufacturing"));
    expect(choices).toEqual([
      "Manufacturing: food, beverages, textiles, apparel (31)",
      "Manufacturing: wood, paper, chemicals, plastics (32)",
      "Manufacturing: metals, machinery, electronics, vehicles (33)",
    ]);
    expect(formatIndustryOption("45", "Retail Trade")).toBe("Retail Trade: codes starting with 45 (45)");
  });

  it("leaves other codes and codes without a label as they are", () => {
    expect(formatIndustryOption("325", "Chemical Manufacturing")).toBe("Chemical Manufacturing (325)");
    expect(formatIndustryOption("32", undefined)).toBe("32");
  });
});
