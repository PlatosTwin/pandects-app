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
  /** The version the account accepted before. Null when it never accepted this document. */
  acceptedVersion: string | null;
  /** The text to compare with. Null when there is none. */
  previous: LegalVersion | null;
  /** The versions since the accepted one, newest first. */
  updates: LegalVersion[];
};

/** The current version against the one before it, for a page that knows no account. */
export function latestLegalChange(document: LegalDocumentKey): LegalChange {
  const { title, path, versions } = LEGAL_HISTORY[document];
  return {
    document,
    title,
    path,
    current: versions.at(-1)!,
    acceptedVersion: null,
    previous: versions.at(-2) ?? null,
    updates: versions.slice(-1),
  };
}

function pendingChange(pending: PendingLegalDocument): LegalChange | null {
  const latest = latestLegalChange(pending.document);
  const { version } = latest.current;
  const accepted = pending.accepted_version;
  // This page is older than the server, or the text changed under one date.
  if (pending.current_version !== version || accepted === version) return null;
  if (accepted === null) return { ...latest, previous: null };
  const { versions } = LEGAL_HISTORY[pending.document];
  // Versions are ISO dates. The oldest text stands in for one that is not kept.
  const base = Math.max(versions.filter((item) => item.version <= accepted).length - 1, 0);
  const previous = versions[base]!;
  return {
    ...latest,
    acceptedVersion: accepted,
    previous: previous === latest.current ? null : previous,
    updates: versions.slice(base + 1).reverse(),
  };
}

export type LegalPromptContent =
  /** The account accepted no document before. */
  | { kind: "new" }
  | { kind: "changes"; changes: LegalChange[] }
  /** Documents changed, but this page cannot tell which. It must not guess. */
  | { kind: "unknown" };

export function legalPromptContent(
  documentsChanged: boolean | undefined,
  pending: PendingLegalDocument[] | undefined,
): LegalPromptContent {
  if (!documentsChanged) return { kind: "new" };
  const changes = (pending ?? []).map(pendingChange);
  const known = changes.filter((change) => change !== null);
  return known.length > 0 && known.length === changes.length
    ? { kind: "changes", changes: known }
    : { kind: "unknown" };
}

/** Page title of the terms prompt, or null for an account that is new to the terms. */
export function legalUpdateTitle(
  documentsChanged: boolean | undefined,
  pending: PendingLegalDocument[] | undefined,
): string | null {
  const content = legalPromptContent(documentsChanged, pending);
  if (content.kind === "new") return null;
  return content.kind === "changes" && content.changes.length === 1
    ? `${content.changes[0]!.title} update`
    : "Updates to our terms";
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
