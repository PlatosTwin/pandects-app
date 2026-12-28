import { readFileSync } from "node:fs";
import { parse } from "yaml";

// The first paint can show the same published figure as Bulk releases without
// fetching the API during a build. Both Vite builds need the same snapshot.
const changelog = readFileSync(new URL("../../bulk/changelog/changelog.yml", import.meta.url), "utf8");
const latest = parse(changelog).releases[0];
const count = latest.stats.row_counts.agreement_index_summary;
if (!Number.isSafeInteger(count) || count < 0 || !/^\d{4}-\d{2}-\d{2}$/.test(latest.version)) {
  throw new Error("Invalid release date or agreement count in bulk/changelog/changelog.yml");
}

export const releaseDefines = {
  __PUBLISHED_RELEASE__: JSON.stringify({ count, version: latest.version }),
};
