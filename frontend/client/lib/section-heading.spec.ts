import { describe, expect, it } from "vitest";
import { splitSearchHeading, splitSectionHeading } from "./section-heading";

describe("splitSectionHeading", () => {
  it.each([
    ["12.19 Parent Guarantee.", "§12.19", "Parent Guarantee."],
    ["SECTION 7.08. Further Action", "§7.08", "Further Action"],
    ["§ 3.1(a) Organization", "§3.1", "(a) Organization"],
    ["Section 3B: Notices", "§3B", "Notices"],
    ["Section 1", "", "Section 1"],
    ["2024 Employee Benefits", "", "2024 Employee Benefits"],
    ["Article 5", "", "Article 5"],
    ["ARTICLE I. DEFINITIONS", "", "ARTICLE I. DEFINITIONS"],
    ["Defined Terms", "", "Defined Terms"],
  ])("separates only clear section numbers in %s", (source, number, title) => {
    expect(splitSectionHeading(source)).toEqual({ number, title });
  });
});

describe("splitSearchHeading", () => {
  it.each([
    ["ARTICLE I. DEFINITIONS", "Art. I", "DEFINITIONS"],
    ["Article XI CERTAIN DEFINITIONS", "Art. XI", "CERTAIN DEFINITIONS"],
    ["Art. iv — Closing", "Art. IV", "Closing"],
    ["Article 10: Notices", "Art. 10", "Notices"],
    ["Section 1.01 Certain Definitions.", "§1.01", "Certain Definitions."],
    ["Article I.", "", "Article I."],
    ["Article 1.01 Scope", "", "Article 1.01 Scope"],
    ["Article IV-A Scope", "", "Article IV-A Scope"],
    ["Article Civil Matters", "", "Article Civil Matters"],
    ["Article Interpretation", "", "Article Interpretation"],
    ["Other definitions", "", "Other definitions"],
  ])("separates the margin label from %s", (source, number, title) => {
    expect(splitSearchHeading(source)).toEqual({ number, title });
  });
});
