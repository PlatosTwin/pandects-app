import type { PublishedRelease } from "../../scripts/published-release";
import type { DumpInfo } from "@shared/insights";
import { API_BASE_URL } from "@/lib/api-config";

declare const __PUBLISHED_RELEASE__: PublishedRelease;

// Only the public API corresponds to the snapshot shipped with this build.
export const published = API_BASE_URL === "https://api.pandects.org" ? __PUBLISHED_RELEASE__ : null;

// Keep each page's figures in its lazy route chunk and off custom API deployments.
export function forPublishedRelease<T extends { sha256: string }>(figures: T) {
  return published?.dumps[0].sha256 === figures.sha256 ? figures : undefined;
}

const dated = published?.dumps.map((dump): DumpInfo => {
  const sql = `https://bulk.pandects.org/dumps/${dump.timestamp}.sql.gz`;
  return { ...dump, sql, manifest: `${sql}.manifest.json`, sha256_url: `${sql}.sha256` };
});

// Pin the initial links to the same file as the displayed size and checksum.
// The live query supplies the mutable latest alias once it resolves.
export const publishedDumps = dated && [{ ...dated[0], timestamp: "latest" }, ...dated];
