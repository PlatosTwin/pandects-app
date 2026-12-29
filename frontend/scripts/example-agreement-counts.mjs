// Figures for the home page's example agreement. capture-insights.mjs runs this
// at each release. Keep it runnable without node_modules.
import assert from "node:assert/strict";
import example from "../client/data/example-agreement.json" with { type: "json" };
import dumps from "./published-dumps.json" with { type: "json" };

const { sha256 } = dumps[0];
export const FEE_TOPIC = "ma.termination.fee.target";

export class StaleApiRelease extends Error {}

async function search(query, request) {
  const params = new URLSearchParams({ page_size: "1", ...query });
  const response = await request(`https://api.pandects.org/v1/search/agreements?${params}`, {
    signal: AbortSignal.timeout(45_000), redirect: "error",
  });
  assert(response.ok, `Search for ${params} returned HTTP ${response.status}`);
  const body = await response.json();
  if (body.dump_version?.hash !== sha256) throw new StaleApiRelease(`Wrong release for ${params}`);
  assert(!body.total_count_is_approximate && Number.isSafeInteger(body.total_count) && body.total_count > 0,
    `Expected an exact count for ${params}`);
  return body;
}

// "Section 7.3. Expenses and Termination Fees." becomes "7.3 Expenses and Termination Fees".
const heading = title => title.trim().replace(/^Section\s+/i, "").replace(/^([\d.]*\d)\.\s/, "$1 ").replace(/\.$/, "");

export async function exampleFigures(request = fetch) {
  const ids = [...new Set(example.sections.flatMap(section => section.topics.map(topic => topic.id)))].sort();
  const topics = {};
  // One request at a time: each count reads the production database.
  for (const id of ids) topics[id] = (await search({ standard_id: id }, request)).total_count;
  const { total_count: matches, results } = await search(
    { standard_id: FEE_TOPIC, year: "2023", sort_by: "value", page_size: "5" }, request);
  const largest = results.map(row => {
    const [section] = row.matched_sections;
    const price = Number(row.transaction_price_total);
    assert(row.target && row.acquirer && price > 0 && section?.section_title, "Incomplete search result");
    return {
      target: row.target, acquirer: row.acquirer, price, agreementUuid: row.agreement_uuid,
      section: heading(section.section_title), sectionUuid: section.section_uuid,
    };
  });
  assert(largest.length === 5 && largest.every((row, i) => !i || largest[i - 1].price >= row.price),
    "Expected the five largest agreements in order");
  return { sha256, matches, topics, largest };
}
