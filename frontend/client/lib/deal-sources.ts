import type { Agreement } from "@shared/agreement";

type StoredSource = NonNullable<Agreement["sources"]>[number];
export type DealSource = Pick<StoredSource, "field" | "url" | "published_at" | "quote"> & {
  /** The part of a mixed price that the source is about. */
  part?: string;
};

/** The sources for these fields, in the order of the fields, without the repeats that fields share. */
export function sourcesFor(sources: readonly DealSource[] | undefined, fields: readonly string[]): DealSource[] {
  const found = new Map<string, DealSource>();
  for (const field of fields) {
    for (const source of sources ?? []) {
      const key = source.url + "\n" + source.quote;
      if (source.field === field && !found.has(key) && publisher(source.url)) found.set(key, source);
    }
  }
  return [...found.values()];
}

/** Who published a source, or null when a stored link is malformed. */
export function publisher(url: string): string | null {
  try {
    const host = new URL(url).hostname.replace(/^www\./, "");
    return host === "sec.gov" ? "SEC filing" : host;
  } catch {
    return null;
  }
}
