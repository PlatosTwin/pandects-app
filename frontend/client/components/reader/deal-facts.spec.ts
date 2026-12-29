import { describe, expect, it } from "vitest";
import type { Agreement } from "@shared/agreement";
import { dealMetadata } from "./deal-facts";

type Source = NonNullable<Agreement["sources"]>[number];
const source = (field: string, quote = field): Source => ({
  field, url: "https://example.com/release", published_at: null, locator: null, quote, model: null,
});
const agreement = (values: Partial<Agreement>) => values as Agreement;
const shown = (values: Partial<Agreement>) =>
  Object.fromEntries(
    dealMetadata(agreement(values)).map(({ label, sources }) => [label, sources?.map(({ quote, part }) => [quote, part])]),
  );

describe("sources in the deal details", () => {
  it("puts each source beside the value it supports", () => {
    const fields = {
      Announced: "announce_date",
      Closed: "close_date",
      Status: "deal_status",
      Attitude: "attitude",
      Purpose: "purpose",
      Consideration: "transaction_consideration",
      "Target industry": "target_industry",
      "Acquirer industry": "acquirer_industry",
      "PE-controlled target": "target_pe",
      "PE sponsor buyer": "acquirer_pe",
    };
    const names = Object.values(fields);
    const values = Object.fromEntries(names.map((name) => [name, name.endsWith("_pe") ? false : "x"]));
    const rows = shown({ ...values, sources: names.map((name) => source(name)) });
    for (const [label, name] of Object.entries(fields)) expect([label, rows[label]]).toEqual([label, [[name, undefined]]]);
  });

  it("shows no source for a value that is missing", () => {
    const rows = shown({
      close_date: null,
      transaction_price_total: null,
      transaction_price_cash: 5,
      sources: [source("close_date"), source("transaction_price_cash")],
    });
    expect([rows.Closed, rows.Value]).toEqual([[], []]);
  });

  it("names the part that a source supports unless it is the whole price", () => {
    const sources = [
      source("transaction_price_cash", "$150 in cash"),
      source("transaction_price_stock", "$158 in stock"),
      source("transaction_price_assets", "no assets"),
      source("transaction_price_total", "$308 in all"),
      source("transaction_price_cash", "cash and stock"),
      source("transaction_price_stock", "cash and stock"),
    ];
    const price = { transaction_price_total: 308, transaction_price_cash: 150, transaction_price_assets: 0, sources };
    expect(shown({ ...price, transaction_price_stock: 158 }).Value).toEqual([
      ["$308 in all", undefined],
      ["$150 in cash", "Cash"],
      ["cash and stock", "Cash, Stock"],
      ["$158 in stock", "Stock"],
    ]);
    const allCash = { ...price, transaction_price_total: 150, transaction_price_stock: 0 };
    expect(shown({ ...price, transaction_price_stock: null }).Value).toContainEqual(["$150 in cash", "Cash"]);
    expect(shown(allCash).Value).toEqual([
      ["$308 in all", undefined],
      ["$150 in cash", undefined],
      ["cash and stock", undefined],
    ]);
  });
});
