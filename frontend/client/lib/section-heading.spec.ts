import { describe, expect, it } from "vitest";
import { splitSectionHeading } from "./section-heading";

describe("splitSectionHeading", () => {
  it.each([
    ["12.19 Parent Guarantee.", "§12.19", "Parent Guarantee."],
    ["SECTION 7.08. Further Action", "§7.08", "Further Action"],
    ["§ 3.1(a) Organization", "§3.1", "(a) Organization"],
    ["Section 3B: Notices", "§3B", "Notices"],
    ["Section 1", "", "Section 1"],
    ["2024 Employee Benefits", "", "2024 Employee Benefits"],
    ["Article 5", "", "Article 5"],
    ["Defined Terms", "", "Defined Terms"],
  ])("separates only clear section numbers in %s", (source, number, title) => {
    expect(splitSectionHeading(source)).toEqual({ number, title });
  });
});
