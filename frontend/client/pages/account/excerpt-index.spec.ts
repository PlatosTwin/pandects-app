import { expect, it } from "vitest";
import type { Favorite } from "@/lib/favorites-api";
import { groupExcerpts, indexExcerpts } from "./excerpt-index";

const fav = {
  id: "f", item_type: "excerpt", agreement_uuid: "a", tags: [],
  note: "Voir la clause “résolutoire”",
  context: { quote: "the Company’s\nMaterial\u00a0 Adverse Effect — as defined", target: "Société Générale", acquirer: "Buyer" },
} as unknown as Favorite;

it.each([
  ["a straight quote", "company's"],
  ["a curly quote", "Company’s"],
  ["a phrase across a line break", "company's material"],
  ["a phrase across printed spaces", "material adverse"],
  ["extra spaces in the query", " adverse   effect "],
  ["a hyphen for a dash", "effect - as"],
  ["no accents, in the note", "resolutoire"],
  ["straight quotes, in the note", '"résolutoire"'],
  ["no accents, in the party", "societe generale"],
])("finds %s", (_, search) => {
  const index = indexExcerpts([fav], {}, {}, false);
  expect(groupExcerpts(index, "agreement", [], search).count).toBe(1);
});

it("does not find words that are not there, or join two words", () => {
  const index = indexExcerpts([fav], {}, {}, false);
  for (const search of ["companys", "materialadverse", "merger"]) {
    expect(groupExcerpts(index, "agreement", [], search).count).toBe(0);
  }
});
