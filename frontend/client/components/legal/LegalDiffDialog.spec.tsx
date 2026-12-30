// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { LegalDiffButton } from "@/components/legal/LegalDiffButton";
import { latestLegalChange, LEGAL_HISTORY } from "@/lib/legal-history";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

// A fixed pair, so a later version does not change what the test expects.
const versionOf = (date: string) => LEGAL_HISTORY.privacy.versions.find(({ version }) => version === date)!;
const change = {
  ...latestLegalChange("privacy"),
  current: versionOf("2026-12-29"),
  previous: versionOf("2026-03-11"),
};

const open = () => {
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <LegalDiffButton change={change} />
    </QueryClientProvider>,
  );
  fireEvent.click(screen.getByRole("button", { name: "See every edit to the Privacy Policy" }));
};

it("marks added and removed words in text, not only in color", async () => {
  vi.stubGlobal("fetch", vi.fn(async (url: string) =>
    new Response(readFileSync(`public${url.split("?")[0]}`, "utf8"))));
  open();
  const dialog = await screen.findByRole("dialog", { name: "Privacy Policy: every edit" });
  expect(await within(dialog).findByRole("heading", { name: "2. Scope" })).toBeTruthy();
  expect(dialog.querySelector("[role=region] ins")!.textContent).toBe(" Added: December 29");
  expect(dialog.querySelector("[role=region] del")!.textContent).toBe(" Removed: March 11");
  fireEvent.keyDown(dialog, { key: "Escape" });
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  await waitFor(() => expect(document.activeElement?.textContent).toBe("See every edit to the Privacy Policy"));
});

it("offers a retry when the text cannot load", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => new Response("", { status: 503 })));
  open();
  expect(await screen.findByText("Could not load the edits")).toBeTruthy();
});
