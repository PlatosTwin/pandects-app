import { describe, expect, it, vi } from "vitest";
import counts from "../client/data/sample-agreement-counts.json" with { type: "json" };
import sample from "../client/data/sample-agreement.json" with { type: "json" };
import dumps from "./published-dumps.json" with { type: "json" };
import { FEE_TOPIC, FEE_YEAR, sampleCounts } from "./sample-agreement-counts.mjs";

const reply = (body) => async () => new Response(JSON.stringify({
  dump_version: { hash: dumps[0].sha256 }, total_count: 12, total_count_is_approximate: false, ...body,
}));

describe("sample agreement counts", () => {
  it("covers exactly the topics on the page", () => {
    const ids = sample.sections.flatMap(section => section.topics.map(topic => topic.id));
    expect(Object.keys(counts.topics).sort()).toEqual([...new Set(ids)].sort());
    expect(counts.matches).toBeGreaterThanOrEqual(sample.matches.length);
    expect(counts.matches).toBeLessThanOrEqual(counts.topics[FEE_TOPIC]);
  });

  it("asks for one exact count per topic and one for the fee table", async () => {
    const request = vi.fn(reply({}));
    const result = await sampleCounts(request);
    expect(result.sha256).toBe(dumps[0].sha256);
    expect(request).toHaveBeenCalledTimes(Object.keys(result.topics).length + 1);
    const last = new URL(request.mock.calls.at(-1)[0]);
    expect(last.searchParams.get("standard_id")).toBe(FEE_TOPIC);
    expect(last.searchParams.get("year")).toBe(String(FEE_YEAR));
  });

  it.each([
    ["another release", { dump_version: { hash: "other" } }],
    ["an estimate", { total_count_is_approximate: true }],
    ["an empty topic", { total_count: 0 }],
  ])("refuses %s", async (_, body) => {
    await expect(sampleCounts(reply(body))).rejects.toThrow();
  });
});
