import type { components } from "@shared/api.gen";
import history from "@shared/legal-history.json";

export type LegalDocumentKey = components["schemas"]["AuthPendingLegalDocument"]["document"];
export type PendingLegalDocument = components["schemas"]["AuthPendingLegalDocument"];

export type LegalVersion = {
  /** ISO date on which the version took effect. */
  version: string;
  /** Path of the Markdown file under `public/legal`. */
  file: string;
  /** What this version changed, in plain words. */
  summary: { topic: string; text: string }[];
};

type LegalHistory = { title: string; path: string; versions: LegalVersion[] };

/** Oldest version first. `backend/tests/test_legal_documents.py` checks the file. */
export const LEGAL_HISTORY = history as Record<LegalDocumentKey, LegalHistory>;

export const LEGAL_DOCUMENT_KEYS = Object.keys(LEGAL_HISTORY) as LegalDocumentKey[];

export function formatLegalDate(version: string): string {
  return new Date(`${version}T00:00:00Z`).toLocaleDateString("en-US", {
    day: "numeric",
    month: "long",
    timeZone: "UTC",
    year: "numeric",
  });
}

export type LegalChange = {
  document: LegalDocumentKey;
  title: string;
  path: string;
  current: LegalVersion;
  /** The version to compare with, or null when there is no earlier text. */
  previous: LegalVersion | null;
  /** The versions after `previous`, newest first. */
  updates: LegalVersion[];
};

/**
 * What changed since `acceptedVersion`. An acceptance that the history does not
 * hold is compared with the version before the current one.
 */
export function legalChange(
  document: LegalDocumentKey,
  acceptedVersion?: string | null,
): LegalChange {
  const { title, path, versions } = LEGAL_HISTORY[document];
  const last = versions.length - 1;
  const accepted = versions.findIndex(({ version }) => version === acceptedVersion);
  const base = accepted >= 0 && accepted < last ? accepted : last - 1;
  return {
    document,
    title,
    path,
    current: versions[last]!,
    previous: versions[base] ?? null,
    updates: versions.slice(base + 1).reverse(),
  };
}

/** The changes to show on a terms prompt. Empty for an account that never accepted any. */
export function legalChanges(
  documentsChanged: boolean | undefined,
  pending: PendingLegalDocument[] | undefined,
): (LegalChange & { isNew: boolean })[] {
  if (!documentsChanged) return [];
  if (pending?.length) {
    return pending.map(({ document, accepted_version }) => ({
      ...legalChange(document, accepted_version),
      isNew: accepted_version === null,
    }));
  }
  // Without the server's list, name the document that changed last.
  const latest = (key: LegalDocumentKey) => LEGAL_HISTORY[key].versions.at(-1)!.version;
  const newest = LEGAL_DOCUMENT_KEYS.map(latest).sort().at(-1);
  return LEGAL_DOCUMENT_KEYS.filter((key) => latest(key) === newest).map((key) => ({
    ...legalChange(key),
    isNew: false,
  }));
}

/** Page title of the terms prompt, or null when nothing changed for this account. */
export function legalUpdateTitle(
  documentsChanged: boolean | undefined,
  pending: PendingLegalDocument[] | undefined,
): string | null {
  const [first, ...others] = legalChanges(documentsChanged, pending);
  if (!first) return null;
  return others.length > 0 ? "Updates to our terms" : `${first.title} update`;
}

/** `Terms of Service`, `Terms of Service and License`, `A, B, and C`. */
export function joinTitles(titles: string[]): string {
  if (titles.length < 3) return titles.join(" and ");
  return `${titles.slice(0, -1).join(", ")}, and ${titles.at(-1)}`;
}

export async function fetchLegalText({ file, version }: LegalVersion): Promise<string> {
  // The version keeps a cached copy of the previous text out of the comparison.
  const response = await fetch(`/legal/${file}?v=${version}`);
  if (!response.ok) throw new Error("Could not load the document.");
  return response.text();
}
