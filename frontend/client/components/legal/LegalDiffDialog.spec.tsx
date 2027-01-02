// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { LegalDiffButton } from "@/components/legal/LegalDiffButton";
import { LEGAL_HISTORY, latestLegalChange } from "@/lib/legal-history";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

// Two fixed versions, so that a new policy does not change what this test sees.
const version = (date: string) => LEGAL_HISTORY.privacy.versions.find((item) => item.version === date)!;
const change = {
  ...latestLegalChange("privacy"),
  current: version("2027-01-01"),
  previous: version("2026-12-29"),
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
  expect(await within(dialog).findByRole("heading", { name: "D. Service providers used on or for the Service" })).toBeTruthy();
  expect(dialog.querySelector("[role=region] ins")!.textContent).toBe(" Added: January 1, 2027");
  expect(dialog.querySelector("[role=region] del")!.textContent).toBe(" Removed: December 29, 2026");
  fireEvent.keyDown(dialog, { key: "Escape" });
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  await waitFor(() => expect(document.activeElement?.textContent).toBe("See every edit to the Privacy Policy"));
});

it("offers a retry when the text cannot load", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => new Response("", { status: 503 })));
  open();
  expect(await screen.findByText("Could not load the edits")).toBeTruthy();
});
