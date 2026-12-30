// @vitest-environment jsdom
/** The file of a chart can fail on a weak connection, or after a deploy while a tab is open. */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import type { ComponentType } from "react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import AgreementIndex from "@/pages/AgreementIndex";
import Leaderboards from "@/pages/Leaderboards";
import TrendsAnalyses from "@/pages/TrendsAnalyses";

vi.mock("@/lib/api-config", async (original) => ({
  ...(await original<typeof import("@/lib/api-config")>()),
  API_BASE_URL: "https://api.pandects.org",
}));
const missing = vi.hoisted(() => () => {
  throw new TypeError("Failed to fetch dynamically imported module");
});
vi.mock("@/components/AgreementIndexCharts", missing);
vi.mock("@/components/AgreementTrendsCharts", missing);
vi.mock("@/components/CounselLeaderboardChart", missing);

const swallow = (event: ErrorEvent) => event.preventDefault();

const firm = { counsel: "Firm 1", deal_count: 4, total_transaction_value: 10 };
const ranked = [{ ...firm, years: [{ year: 2026, deal_count: 4, total_transaction_value: 10 }] }];
const side = { top_by_count: ranked, top_by_value: ranked, annual: [{ year: 2026, top_by_count: [firm], top_by_value: [firm] }] };

beforeEach(() => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  window.addEventListener("error", swallow);
  vi.stubGlobal("fetch", vi.fn(async (request: RequestInfo | URL) => {
    const url = request instanceof Request ? request.url : String(request);
    if (url.includes("counsel-leaderboards")) return Response.json({ buy_side: side, sell_side: side });
    throw new TypeError("Failed to fetch");
  }));
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  vi.stubGlobal("matchMedia", (media: string) => ({
    matches: false, media, addEventListener() {}, removeEventListener() {},
  }));
});
afterEach(() => {
  cleanup();
  window.removeEventListener("error", swallow);
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it.each<[string, ComponentType, number]>([
  ["Agreement index", AgreementIndex, 2],
  ["Trends & analyses", TrendsAnalyses, 2],
  ["Leaderboards", Leaderboards, 1],
])("keeps the %s page and its tables when a chart file does not load", async (title, Page, charts) => {
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter><Page /></MemoryRouter>
    </QueryClientProvider>,
  );
  if (Page === Leaderboards) {
    const [chart] = screen.getAllByRole<HTMLButtonElement>("radio", { name: "Chart" });
    await vi.waitFor(() => expect(chart.disabled).toBe(false));
    fireEvent.click(chart);
  }
  expect(await screen.findAllByText("This chart could not load.")).toHaveLength(charts);
  expect(screen.getAllByRole("button", { name: /Try again|Reload page/ }).length).toBeGreaterThanOrEqual(charts);
  expect(screen.getByRole("heading", { level: 1, name: title })).toBeTruthy();
  expect(document.querySelectorAll("table").length).toBeGreaterThan(0);
});
