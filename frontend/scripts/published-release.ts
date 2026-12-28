import { readFileSync } from "node:fs";
import { parse } from "yaml";

// The first paint can show the same published figure as Bulk releases without
// fetching the API during a build. Both Vite builds need the same snapshot.
const changelog = readFileSync(new URL("../../bulk/changelog/changelog.yml", import.meta.url), "utf8");
const latest = parse(changelog).releases[0];
const { agreement_index_summary: count, sections } = latest.stats.row_counts;
if (![count, sections].every(n => Number.isSafeInteger(n) && n >= 0) || !/^\d{4}-\d{2}-\d{2}$/.test(latest.version)) {
  throw new Error("Invalid release date or row counts in bulk/changelog/changelog.yml");
}

export const releaseDefines = {
  __PUBLISHED_RELEASE__: JSON.stringify({ count, sections, version: latest.version }),
};
