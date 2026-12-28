import { readFileSync } from "node:fs";
import { parse } from "yaml";
import type { ChangelogResponse } from "../shared/insights";
import index from "../client/data/agreement-index.json" with { type: "json" };
import dumps from "./published-dumps.json" with { type: "json" };

// Both Vite builds use the same verified metadata without contacting the API.
const changelog = readFileSync(new URL("../../bulk/changelog/changelog.yml", import.meta.url), "utf8");
const { releases }: ChangelogResponse = parse(changelog);
for (const [index, dump] of dumps.entries()) {
  if (!/^public_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$/.test(dump.timestamp)
    || !/^[a-f0-9]{64}$/.test(dump.sha256)
    || !Number.isSafeInteger(dump.size_bytes) || dump.size_bytes <= 0
    || (index > 0 && dumps[index - 1].timestamp <= dump.timestamp)) {
    throw new Error(`Invalid or out-of-order entry in published-dumps.json at index ${index}`);
  }
}

const recent = releases.slice(0, 3).map(({ version, stats, dump_key, dump_sha256 }, index) => {
  // Older releases can predate the changelog. Same-day repushes have a .2, .3, … suffix.
  const dump = dumps.find(entry => dump_key === `dumps/${entry.timestamp}.sql.gz`);
  const { agreement_index_summary, sections } = stats?.row_counts ?? {};
  if (!dump || (index === 0 && dump !== dumps[0]) || dump_sha256 !== dump.sha256
    || version.replace(/\.\d+$/, "") !== dump.timestamp.slice(7, 17)
    || ![agreement_index_summary, sections].every(n => Number.isSafeInteger(n) && n >= 0)) {
    throw new Error(`Check changelog counts and regenerate published-dumps.json for ${version}`);
  }
  return { version, dump_key, dump_sha256, stats: { row_counts: { agreement_index_summary, sections } } };
});
const { agreement_index_summary: count, sections } = recent[0].stats.row_counts;
// Send only the chart points to the homepage. Keep the full index in its lazy route.
const processed = new Map<number, number>();
if (index.sha256 === dumps[0].sha256) {
  for (const { year, color, count } of index.status.years) {
    processed.set(year, (processed.get(year) ?? 0) + (color === "green" ? count : 0));
  }
}
const filingYears = [...processed].sort(([a], [b]) => a - b);
const snapshot = {
  count, sections, filingYears,
  summary: index.sha256 === dumps[0].sha256 ? index.summary : null,
  version: recent[0].version.slice(0, 10), dumps, releases: recent,
};
export type PublishedRelease = typeof snapshot;

export const releaseDefines = {
  __PUBLISHED_RELEASE__: JSON.stringify(snapshot),
};
