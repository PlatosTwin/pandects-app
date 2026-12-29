import { describe, expect, it, vi } from "vitest";
import figures from "../client/data/example-agreement-counts.json" with { type: "json" };
import example from "../client/data/example-agreement.json" with { type: "json" };
import dumps from "./published-dumps.json" with { type: "json" };
import { FEE_TOPIC, exampleFigures } from "./example-agreement-counts.mjs";

const row = (price, section_title) => ({
  target: "Target", acquirer: "Acquirer", transaction_price_total: price, agreement_uuid: `a${price}`,
  matched_sections: [{ section_title, section_uuid: `s${price}` }],
});
const results = [
  row(5, "Section 11.04. Expenses."), row(4, "8.2 Effect of Termination."), row(3, "7.3. Expenses and Termination Fees."),
  row(2, "Section 7.4 Breakup Fee; Expenses."), row(1, "Termination Fee"),
];
const reply = body => async () => Response.json({
  dump_version: { hash: dumps[0].sha256 }, total_count: 12, total_count_is_approximate: false, results, ...body,
});

describe("example agreement figures", () => {
  it("cover exactly the topics on the page", () => {
    const ids = example.sections.flatMap(section => section.topics.map(topic => topic.id));
    expect(Object.keys(figures.topics).sort()).toEqual([...new Set(ids)].sort());
    expect(figures.largest).toHaveLength(5);
    expect(figures.matches).toBeLessThanOrEqual(figures.topics[FEE_TOPIC]);
  });

  it("take one exact count per topic and the five largest fee agreements", async () => {
    const request = vi.fn(reply({}));
    const captured = await exampleFigures(request);
    expect(captured.sha256).toBe(dumps[0].sha256);
    expect(request).toHaveBeenCalledTimes(Object.keys(captured.topics).length + 1);
    expect(Object.fromEntries(new URL(request.mock.calls.at(-1)[0]).searchParams))
      .toEqual({ standard_id: FEE_TOPIC, year: "2023", sort_by: "value", page_size: "5" });
    expect(captured.largest.map(({ section }) => section)).toEqual([
      "11.04 Expenses", "8.2 Effect of Termination", "7.3 Expenses and Termination Fees",
      "7.4 Breakup Fee; Expenses", "Termination Fee",
    ]);
  });

  it.each([
    ["another release", { dump_version: { hash: "other" } }, "Wrong release"],
    ["an estimate", { total_count_is_approximate: true }, "exact count"],
    ["an empty topic", { total_count: 0 }, "exact count"],
    ["missing rows", { results: results.slice(1) }, "five largest"],
    ["rows out of order", { results: results.toReversed() }, "five largest"],
  ])("refuse %s", async (_, body, message) => {
    await expect(exampleFigures(reply(body))).rejects.toThrow(message);
  });
});
