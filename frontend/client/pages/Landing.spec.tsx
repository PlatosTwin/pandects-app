// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DOCS_HOME_URL, DOCS_MCP_SETUP_URL } from "@/components/navigation-links";
import { keys } from "@/lib/query-keys";
import Landing from "./Landing";

const client = new QueryClient({
  defaultOptions: { queries: { enabled: false, staleTime: Infinity, retry: false } },
});

function renderPage() {
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <Landing />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => {
  cleanup();
  client.clear();
  vi.unstubAllGlobals();
});

describe("Daylight homepage", () => {
  it("puts Deals and the example after the three data links even before data loads", () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
    renderPage();
    const nav = screen.getByRole("navigation", { name: "Get the data" });
    expect(within(nav).getAllByRole("link").map((a) => a.getAttribute("href")))
      .toEqual([DOCS_MCP_SETUP_URL, DOCS_HOME_URL, "/bulk-data", "/search?mode=transactions", "#example"]);
    const deals = within(nav).getByRole("link", { name: /^Browse deals/ });
    expect(deals.getAttribute("target")).toBeNull();
    expect(screen.queryByRole("searchbox")).toBeNull();
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("M&A agreements");
    expect(screen.getByRole("link", { name: "Free, open-source database" }).getAttribute("href")).toBe("/license");
    const chart = screen.getByRole("figure", { name: "Agreements by year", busy: true });
    const releases = screen.getByRole("region", { name: "Bulk releases", busy: true });
    expect(chart.querySelector(".filing-bars")?.getAttribute("aria-hidden")).toBe("true");
    expect(chart.querySelector(".filing-years")).toBeTruthy();
    expect(screen.queryByRole("slider")).toBeNull();
    expect(within(releases).queryByRole("table")).toBeNull();
    expect(releases.querySelectorAll("tbody tr")).toHaveLength(3);
    expect(screen.queryByText("Try again")).toBeNull();
  });

  it("reveals each loaded section independently without exposing placeholder data", async () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
    renderPage();
    client.setQueryData(keys.agreements.dealTypesSummary, {
      years: [{ year: 2025, deal_type: "merger", count: 43 }],
    });
    const chart = await screen.findByRole("figure", { name: "Agreements by year", busy: false });
    expect(within(chart).getByRole("slider").getAttribute("aria-valuetext")).toBe("2025, 43 agreements this year, 43 total");
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("43 M&A agreements");
    expect(screen.getByRole("region", { name: "Bulk releases", busy: true })).toBeTruthy();
    client.setQueryData(keys.changelog, { releases: [] });
    const releases = await screen.findByRole("region", { name: "Bulk releases", busy: false });
    expect(within(releases).getByRole("button", { name: "Try again" })).toBeTruthy();
    expect(screen.getByRole("slider")).toBeTruthy();
  });

  it("counts indexed agreements and updates the highlighted year and accessible count together", () => {
    client.setQueryData(keys.agreements.statusSummary, {
      years: [
        { year: 2025, color: "green", count: 274 },
        { year: 2024, color: "green", count: 1019 },
        { year: 2024, color: "yellow", count: 1 },
        { year: 2024, color: "gray", count: 50 },
      ],
    });
    client.setQueryData(keys.agreements.dealTypesSummary, {
      years: [
        { year: 2025, deal_type: "merger", count: 274 },
        { year: 2024, deal_type: "merger", count: 1019 },
        { year: 2024, deal_type: "unknown", count: 1 },
      ],
    });
    client.setQueryData(keys.dumps, []);
    client.setQueryData(keys.changelog, { releases: [] });
    renderPage();
    expect(screen.getByRole("heading", { level: 1 }).textContent).toContain("1,294");
    expect(screen.getByText("through 2025")).toBeTruthy();
    const annual = within(screen.getByRole("figure", { name: "Agreements by year" }));
    const ruler = screen.getByRole("slider", { name: "Agreements filed through year" });
    expect(ruler.getAttribute("aria-valuetext")).toBe("2025, 1,294 agreements since 2024");
    const slider = screen.getByRole("slider", { name: "Agreements by year" });
    expect(slider.getAttribute("aria-valuetext")).toBe("2025, 274 agreements this year, 1,294 total");
    fireEvent.change(slider, { target: { value: "0" } });
    expect(ruler.getAttribute("aria-valuetext")).toBe("2024, 1,020 agreements since 2024");
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("1,020 M&A agreements");
    expect(screen.getByText("through 2024")).toBeTruthy();
    expect(annual.getByRole("status").textContent).toBe("1,020 in 2024");
    expect(annual.getByRole("status").getAttribute("aria-live")).toBe("off");
    fireEvent.change(ruler, { target: { value: "1" } });
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("1,294 M&A agreements");
    expect(annual.getByRole("status").textContent).toBe("274 in 2025");
  });

  it("shows the example agreement that the hero links to", async () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
    renderPage();
    expect(await screen.findByRole("heading", { name: "Example deal: Cisco buys Splunk" })).toBeTruthy();
    const scrollIntoView = vi.fn();
    Element.prototype.scrollIntoView = scrollIntoView;
    // fireEvent returns false when the handler cancels the browser's own jump.
    expect(fireEvent.click(screen.getByRole("link", { name: /^See an example deal/ }))).toBe(false);
    expect(scrollIntoView).toHaveBeenCalledExactlyOnceWith({ behavior: "smooth" });
    expect(document.activeElement?.id).toBe("example");
  });

  it("keeps the selected filing year through gaps and follows new data at the latest position", async () => {
    const update = (years: number[]) => client.setQueryData(keys.agreements.dealTypesSummary, {
      years: years.map((year) => ({ year, deal_type: "merger", count: 20 })),
    });
    update([2020, 2023, 2025]);
    client.setQueryData(keys.dumps, []);
    client.setQueryData(keys.changelog, { releases: [] });
    renderPage();
    const ruler = screen.getByRole("slider", { name: "Agreements filed through year" });
    fireEvent.change(ruler, { target: { value: "1" } });
    expect(screen.getByText("through 2023")).toBeTruthy();
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("40 M&A agreements");
    update([2019, 2020, 2023, 2025]);
    expect(await screen.findByText("60")).toBeTruthy();
    expect(screen.getByText("through 2023")).toBeTruthy();
    fireEvent.change(ruler, { target: { value: "3" } });
    update([2019, 2020, 2023, 2025, 2026]);
    expect(await screen.findByText("through 2026")).toBeTruthy();
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("100 M&A agreements");
  });

  it("pairs the three newest versions with immutable manifests and tolerates missing counts", () => {
    client.setQueryData(keys.agreements.dealTypesSummary, { years: [] });
    client.setQueryData(keys.dumps, [
      { timestamp: "latest", size_bytes: 3842424090, sha256: "abc", manifest: "/latest" },
      { timestamp: "public_2026-12-27", sha256: "abc", manifest: "/incomplete", sql: "/partial.sql.gz" },
      { timestamp: "public_2026-12-26", sha256: "abc", manifest: "/dated", sql: "/dated.sql.gz", sha256_url: "/sum" },
    ]);
    client.setQueryData(keys.changelog, {
      releases: [2026, 2025, 2024, 2023].map((year) => ({
        version: year === 2026 ? "2026-12-26.2" : `${year}-12-26`,
        dump_key: String(year),
        dump_sha256: year === 2026 ? "abc" : String(year),
        stats: year === 2026
          ? { row_counts: { agreement_index_summary: 13001, agreements: 17000, sections: 245990 } }
          : null,
      })),
    });
    renderPage();
    expect(screen.getByText("Free · MariaDB · 3.84 GB compressed")).toBeTruthy();
    expect(screen.getByRole("link", { name: "Agreements by year" }).getAttribute("href")).toBe("/agreement-index");
    const table = within(screen.getByRole("table", { name: "Bulk releases" }));
    expect(table.getByRole("columnheader", { name: "Raw section rows" })).toBeTruthy();
    expect(table.getAllByRole("row")).toHaveLength(4);
    expect(table.getByRole("link").getAttribute("href")).toBe("/dated");
    expect(table.getByText("Dec 26, 2026 (v2)")).toBeTruthy();
    expect(table.getByText("13,001")).toBeTruthy();
    expect(table.getByText("245,990")).toBeTruthy();
    expect(table.queryByText(/2023/)).toBeNull();
    expect(table.getAllByText("—")).toHaveLength(4);
  });
});
