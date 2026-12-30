// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import AgreementIndex from "./AgreementIndex";
import Leaderboards from "./Leaderboards";
import TrendsAnalyses from "./TrendsAnalyses";

// The figures built into the pages belong to the public API only.
vi.mock("@/lib/api-config", async (original) => ({
  ...(await original<typeof import("@/lib/api-config")>()),
  API_BASE_URL: "https://api.pandects.org",
}));

beforeEach(() => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  // The deal types load as their panel comes near.
  vi.stubGlobal("IntersectionObserver", class {
    constructor(private seen: IntersectionObserverCallback) {}
    observe() { this.seen([{ isIntersecting: true }] as IntersectionObserverEntry[], this as never); }
    disconnect() {}
  });
  window.matchMedia = ((media: string) => ({
    matches: false, media, addEventListener() {}, removeEventListener() {},
  })) as never;
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

// Google keeps a page that shows only an error out of search results.
it.each([
  ["Agreement index", AgreementIndex, 3],
  ["Leaderboards", Leaderboards, 1],
  ["Trends & analyses", TrendsAnalyses, 1],
] as const)("%s keeps the published figures when the API does not answer", async (_name, Page, notes) => {
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter><Page /></MemoryRouter>
    </QueryClientProvider>,
  );
  await vi.waitFor(() => expect(screen.getAllByText(/The latest figures did not load/)).toHaveLength(notes));
  expect(screen.queryByRole("alert")).toBeNull();
  expect(document.querySelectorAll("tbody tr").length).toBeGreaterThan(20);
  expect(document.body.textContent).toMatch(/These are from the \w+ \d+, 2\d{3} release/);
});
