// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ComponentType } from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import About from "./About";
import AgreementIndex from "./AgreementIndex";
import Leaderboards from "./Leaderboards";
import TrendsAnalyses from "./TrendsAnalyses";

// The figures built into the pages belong to the public API only.
vi.mock("@/lib/api-config", async (original) => ({
  ...(await original<typeof import("@/lib/api-config")>()),
  API_BASE_URL: "https://api.pandects.org",
}));

function open(Page: ComponentType) {
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter><main tabIndex={-1}><Page /></main></MemoryRouter>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  // The deal types load as their panel comes near.
  vi.stubGlobal("IntersectionObserver", class {
    constructor(private seen: IntersectionObserverCallback) {}
    observe(target: Element) { this.seen([{ isIntersecting: true, target }] as IntersectionObserverEntry[], this as never); }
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
  open(Page);
  await vi.waitFor(() => expect(screen.getAllByText(/The latest figures did not load/)).toHaveLength(notes));
  expect(screen.queryByRole("alert")).toBeNull();
  expect(document.querySelectorAll("tbody tr").length).toBeGreaterThan(20);
  expect(document.body.textContent).toMatch(/These are from the \w+ \d+, 2\d{3} release/);
});

it("keeps the totals of the About page", async () => {
  open(About);
  await screen.findByText(/The latest figures did not load/);
  expect(screen.queryByText("Unavailable")).toBeNull();
});

it("keeps the chart control, and repeats every failed request with one press", async () => {
  open(AgreementIndex);
  await vi.waitFor(() => expect(screen.getAllByText(/The latest figures did not load/)).toHaveLength(3));
  expect(screen.getByLabelText("Deal type chart mode")).toBeTruthy();
  const paths = () => vi.mocked(fetch).mock.calls.map(([url]) => new URL(String(url instanceof Request ? url.url : url)).pathname);
  const first = new Set(paths());
  vi.mocked(fetch).mockClear().mockReturnValue(new Promise(() => {}));
  const [button] = screen.getAllByRole("button", { name: "Try again" });
  button.focus();
  fireEvent.click(button);
  await vi.waitFor(() => expect(new Set(paths())).toEqual(first));
  expect(first.size).toBe(3);
  // The button goes away, and the keyboard keeps its place.
  await vi.waitFor(() => expect(document.activeElement).toBe(screen.getByRole("main")));
});
