// Run with npm run capture:sample-counts after a release, once the API serves it.
// The home page hides these counts while they belong to an older release.
import { realpathSync } from "node:fs";
import { writeFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";
import sample from "../client/data/sample-agreement.json" with { type: "json" };
import dumps from "./published-dumps.json" with { type: "json" };

const { sha256 } = dumps[0];
export const FEE_TOPIC = "ma.termination.fee.target";
export const FEE_YEAR = 2023;

async function countAgreements(query, request) {
  const params = new URLSearchParams({ ...query, page_size: "1" });
  const response = await request(`https://api.pandects.org/v1/search/agreements?${params}`, {
    redirect: "error",
    signal: AbortSignal.timeout(30_000),
  });
  if (!response.ok) throw new Error(`Search for ${params} returned HTTP ${response.status}`);
  const body = await response.json();
  if (body.dump_version?.hash !== sha256) throw new Error("The API serves another release");
  if (body.total_count_is_approximate || !Number.isSafeInteger(body.total_count) || body.total_count <= 0) {
    throw new Error(`Expected an exact count for ${params}`);
  }
  return body.total_count;
}

export async function sampleCounts(request = fetch) {
  const ids = [...new Set(sample.sections.flatMap(section => section.topics.map(topic => topic.id)))].sort();
  const topics = {};
  // One request at a time: each count reads the production database.
  for (const id of ids) topics[id] = await countAgreements({ standard_id: id }, request);
  const matches = await countAgreements({ standard_id: FEE_TOPIC, year: String(FEE_YEAR) }, request);
  return { sha256, matches, topics };
}

if (process.argv[1] && import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href) {
  const counts = await sampleCounts();
  const file = new URL("../client/data/sample-agreement-counts.json", import.meta.url);
  await writeFile(file, `${JSON.stringify(counts, null, 2)}\n`);
  console.log(`Wrote ${Object.keys(counts.topics).length} topic counts`);
}
