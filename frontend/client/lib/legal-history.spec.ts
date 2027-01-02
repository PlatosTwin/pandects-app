import { describe, expect, it } from "vitest";

import { LEGAL_HISTORY, legalPromptContent, legalUpdateTitle, type PendingLegalDocument } from "@/lib/legal-history";

const current = LEGAL_HISTORY.privacy.versions.at(-1)!.version;
const privacy = (accepted_version: string | null, current_version = current): PendingLegalDocument[] => [
  { document: "privacy", current_version, accepted_version },
];

describe("legalPromptContent", () => {
  it("lists every version since the accepted one, newest first", () => {
    const content = legalPromptContent(true, privacy("2025-12-21"));
    if (content.kind !== "changes") throw new Error(content.kind);
    expect(content.changes[0]!.updates.map(({ version }) => version)).toEqual(
      LEGAL_HISTORY.privacy.versions.slice(1).map(({ version }) => version).reverse(),
    );
    expect(content.changes[0]!.previous!.version).toBe("2025-12-21");
  });

  it("keeps the server's date for an accepted version whose text is not kept", () => {
    const content = legalPromptContent(true, privacy("2025-01-01"));
    if (content.kind !== "changes") throw new Error(content.kind);
    expect(content.changes[0]!.acceptedVersion).toBe("2025-01-01");
    expect(content.changes[0]!.previous!.version).toBe("2025-12-21");
  });

  it.each([
    ["no list", undefined],
    ["an empty list", []],
    ["a newer version on the server than on this page", privacy(current, "2999-01-01")],
    ["a changed text under the same date", privacy(current)],
  ])("does not guess with %s", (_name, pending) => {
    expect(legalPromptContent(true, pending)).toEqual({ kind: "unknown" });
    expect(legalUpdateTitle(true, pending)).toBe("Updates to our terms");
  });

  it("shows no update to an account that accepted nothing before", () => {
    expect(legalPromptContent(false, privacy(null))).toEqual({ kind: "new" });
    expect(legalUpdateTitle(undefined, undefined)).toBeNull();
  });
});
