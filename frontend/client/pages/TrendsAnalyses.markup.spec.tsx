// @vitest-environment jsdom
/**
 * Locks the rendered markup of the Trends & Analyses page: both tab panels,
 * the heatmap cells, and the data and formatters each chart receives, in
 * every metric mode. These numbers are public, so a changed share, percentile
 * band or label shows up here as a snapshot diff.
 */
import type { ReactNode } from "react";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import type { AgreementTrendsResponse } from "@shared/insights";

const trends = vi.fn();
vi.mock("@/hooks/use-insights", () => ({
  useAgreementTrends: () => trends(),
}));
// Radix renders only the active tab; render both so one snapshot covers both panels.
vi.mock("@/components/ui/tabs", () => ({
  Tabs: ({ children, className }: { children: ReactNode; className?: string }) => (
    <div data-mock="tabs" className={className}>
      {children}
    </div>
  ),
  TabsList: ({ children }: { children: ReactNode }) => <div data-mock="tabs-list">{children}</div>,
  TabsTrigger: ({ children, value }: { children: ReactNode; value: string }) => (
    <span data-mock="tabs-trigger" data-value={value}>
      {children}
    </span>
  ),
  TabsContent: ({
    children,
    value,
    className,
  }: {
    children: ReactNode;
    value: string;
    className?: string;
  }) => (
    <div data-mock="tabs-content" data-value={value} className={className}>
      {children}
    </div>
  ),
}));
vi.mock("@/components/AgreementTrendsCharts", () => {
  const SAMPLE_VALUES = [0, 0.4, 12.5, 1234.5, 2_500_000, 7_250_000_000];
  const dump = (name: string) => (props: Record<string, unknown>) => {
    const formatter = props.valueFormatter as ((value: number) => string) | undefined;
    return (
      <pre data-testid={name}>
        {JSON.stringify(
          {
            ...props,
            valueFormatter: formatter ? SAMPLE_VALUES.map((value) => formatter(value)) : undefined,
          },
          null,
          1,
        )}
      </pre>
    );
  };
  return {
    TrendsStackedShareAreaChart: dump("stacked-share-chart"),
    TrendsMedianBandChart: dump("median-band-chart"),
    TrendsPercentLineChart: dump("percent-line-chart"),
  };
});

import TrendsAnalyses from "./TrendsAnalyses";

const industryRows = [
  ["technology", 10, 5_000_000],
  ["healthcare", 8, 9_000_000],
  ["energy", 8, 1_000_000],
  ["financials", 6, 0],
  ["Unspecified", 5, 2_000_000],
  ["real_estate", 4, 3_000_000],
  ["industrials", 3, 700_000],
  ["utilities", 2, 8_000_000],
] as const;

const trendsData: AgreementTrendsResponse = {
  ownership: {
    mix_by_year: [
      {
        year: 2020,
        public_deal_count: 12,
        private_deal_count: 30,
        public_total_transaction_value: 1_500_000_000,
        private_total_transaction_value: 420_000_000,
      },
      {
        year: 2021,
        public_deal_count: 0,
        private_deal_count: 4,
        public_total_transaction_value: 0,
        private_total_transaction_value: 12_345,
      },
    ],
    deal_size_by_year: [
      {
        year: 2020,
        public_deal_count: 12,
        private_deal_count: 30,
        public_p25_transaction_value: 100,
        public_median_transaction_value: 250,
        public_p75_transaction_value: 900,
        private_p25_transaction_value: 50,
        private_median_transaction_value: 60,
        private_p75_transaction_value: 40,
      },
      {
        year: 2021,
        public_deal_count: 0,
        private_deal_count: 4,
        public_p25_transaction_value: null,
        public_median_transaction_value: null,
        public_p75_transaction_value: 700,
        private_p25_transaction_value: 10,
        private_median_transaction_value: 20,
        private_p75_transaction_value: null,
      },
    ],
    buyer_type_matrix: [
      { target_bucket: "public", buyer_bucket: "public_buyer", deal_count: 9, median_transaction_value: 2_000_000 },
      { target_bucket: "public", buyer_bucket: "private_equity", deal_count: 3, median_transaction_value: null },
      { target_bucket: "private", buyer_bucket: "public_buyer", deal_count: 18, median_transaction_value: 400_000 },
      { target_bucket: "private", buyer_bucket: "private_strategic", deal_count: 0, median_transaction_value: 10 },
      { target_bucket: "private", buyer_bucket: "other", deal_count: 1, median_transaction_value: 9_000_000 },
    ],
  },
  industries: {
    target_industries_by_year: [
      ...industryRows.map(([industry, dealCount, value]) => ({
        year: 2020,
        industry,
        deal_count: dealCount,
        total_transaction_value: value,
      })),
      { year: 2021, industry: "technology", deal_count: 4, total_transaction_value: 100 },
      { year: 2021, industry: "utilities", deal_count: 9, total_transaction_value: 50 },
      { year: 2022, industry: "energy", deal_count: 0, total_transaction_value: 0 },
    ],
    pairings: [
      { target_industry: "technology", acquirer_industry: "technology", deal_count: 7, total_transaction_value: 70 },
      { target_industry: "technology", acquirer_industry: "financials", deal_count: 2, total_transaction_value: 900 },
      { target_industry: "healthcare", acquirer_industry: "healthcare", deal_count: 5, total_transaction_value: 5_000 },
      { target_industry: "energy", acquirer_industry: "utilities", deal_count: 5, total_transaction_value: 1 },
      { target_industry: "financials", acquirer_industry: "energy", deal_count: 1, total_transaction_value: 0 },
      { target_industry: "real_estate", acquirer_industry: "real_estate", deal_count: 1, total_transaction_value: 3 },
      { target_industry: "utilities", acquirer_industry: "industrials", deal_count: 1, total_transaction_value: 2 },
    ],
  },
} as unknown as AgreementTrendsResponse;

/** One tag per line keeps the snapshot small and its diffs readable. */
function markupLines(container: HTMLElement): string {
  return container.innerHTML.replace(/></g, ">\n<");
}

beforeAll(() => {
  window.matchMedia = ((query: string) => ({
    matches: false,
    media: query,
    onchange: null,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    addListener: () => undefined,
    removeListener: () => undefined,
    dispatchEvent: () => false,
  })) as unknown as typeof window.matchMedia;
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  trends.mockReset();
});

describe("TrendsAnalyses markup", () => {
  it("renders the same markup in the default and the value metric modes", async () => {
    trends.mockReturnValue({
      data: trendsData,
      isLoading: false,
      error: null,
      apiError: null,
      refetch: vi.fn(),
    });
    const { container } = render(
      <MemoryRouter initialEntries={["/trends-analyses"]}>
        <TrendsAnalyses />
      </MemoryRouter>,
    );
    await screen.findAllByTestId("median-band-chart");
    await screen.findAllByTestId("percent-line-chart");
    const heatmap = within(screen.getByRole("table", { name: /industry pairing heatmap/ }));
    expect(heatmap.getByRole("columnheader", { name: /Target industry/ })).toBeTruthy();
    expect(heatmap.getByRole("columnheader", { name: "Acquirer industry" }).getAttribute("colspan")).toBe("5");
    expect(screen.getByText(/Each agreement counts separately/)).toBeTruthy();
    expect(screen.getByText(/ranked separately by agreement count/i)).toBeTruthy();
    expect(screen.getByText(/Share of agreements by target industry/i)).toBeTruthy();
    expect(markupLines(container)).toMatchSnapshot("agreement count metrics");

    for (const name of ["Value", "Median value"]) {
      for (const radio of screen.getAllByRole("radio", { name })) {
        fireEvent.click(radio);
      }
    }
    expect(screen.getByText(/ranked separately by total transaction value/i)).toBeTruthy();
    expect(screen.getByText(/Share of reported value by target industry/i)).toBeTruthy();
    expect(markupLines(container)).toMatchSnapshot("value metrics");
  });

  it("exposes annual values, missing percentiles and shares as the chart metrics change", async () => {
    trends.mockReturnValue({ data: trendsData, isLoading: false, error: null });
    render(<MemoryRouter><TrendsAnalyses /></MemoryRouter>);
    await screen.findByTestId("percent-line-chart");
    const charts = [
      ...screen.getAllByTestId("stacked-share-chart"),
      screen.getByTestId("median-band-chart"),
      screen.getByTestId("percent-line-chart"),
    ];
    expect(charts).toHaveLength(4);
    for (const chart of charts) {
      const { tableId } = JSON.parse(chart.textContent!);
      const summary = document.getElementById(tableId)!;
      expect(summary.tagName).toBe("SUMMARY");
      expect(summary.closest("section")).toBe(chart.closest("section"));
      fireEvent.click(summary);
      await within(summary.closest("details")!).findByRole("table");
    }

    const cells = (caption: RegExp, year: number) => {
      const table = screen.getByRole("table", { name: caption });
      const heading = within(table).getByRole("rowheader", { name: String(year) });
      return within(heading.closest("tr")!).getAllByRole("cell").map(cell =>
        cell.querySelector(".sr-only")?.textContent ?? cell.textContent,
      );
    };
    expect(cells(/Positive transaction prices in USD/, 2021)).toEqual([
      "Unavailable", "Unavailable", "$700", "$10", "$20", "Unavailable",
    ]);
    expect(cells(/Agreement count and share by target type/, 2020)).toEqual(["12", "28.6%", "30", "71.4%"]);
    expect(cells(/Agreement count and share by target industry/, 2020)).toEqual([
      "10 (21.7%)", "2 (4.3%)", "8 (17.4%)", "8 (17.4%)", "6 (13.0%)", "5 (10.9%)", "7 (15.2%)",
    ]);
    expect(cells(/industries’ share of agreements/, 2020)).toEqual(["73.9%"]);
    for (const radio of screen.getAllByRole("radio", { name: "Value" })) fireEvent.click(radio);
    expect(cells(/USD and share by target type/, 2021)).toEqual(["$0", "0.0%", "$12.3K", "100.0%"]);
    expect(cells(/USD and share by target industry/, 2021)).toEqual([
      "$0 (0.0%)", "$50 (33.3%)", "$100 (66.7%)", "$0 (0.0%)", "$0 (0.0%)", "$0 (0.0%)", "$0 (0.0%)",
    ]);
    expect(cells(/industries’ share of reported value/, 2020)).toEqual(["94.1%"]);
    expect(cells(/industries’ share of reported value/, 2022)).toEqual(["0.0%"]);
  });

  it("shows a single buyer column with each target on narrow screens", async () => {
    const matchMedia = window.matchMedia;
    vi.spyOn(window, "matchMedia").mockImplementation((query) => ({
      ...matchMedia(query),
      matches: query.includes("max-width"),
    }));
    trends.mockReturnValue({ data: trendsData, isLoading: false, error: null });
    render(
      <MemoryRouter initialEntries={["/trends-analyses"]}>
        <TrendsAnalyses />
      </MemoryRouter>,
    );
    for (const [name, label] of [
      ["Target type by buyer type heatmap", "Buyer type"],
      ["Target versus acquirer industry pairing heatmap", "Acquirer industry"],
    ]) {
      expect(await screen.findByRole("combobox", { name: label })).toBeTruthy();
      const table = within(screen.getByRole("table", { name }));
      expect(table.getAllByRole("columnheader")).toHaveLength(2);
      expect(table.getAllByRole("cell")).toHaveLength(table.getAllByRole("rowheader").length);
    }
    const summary = screen.getByText("View annual agreement counts by target industry");
    expect(summary.parentElement?.querySelector("table")).toBeNull();
    fireEvent.click(summary);
    const region = await screen.findByRole("region", { name: /Agreement count and share by target industry/ });
    expect(region.tabIndex).toBe(0);
    expect(region.classList.contains("overflow-auto")).toBe(true);
    expect(within(region).getAllByRole("columnheader")).toHaveLength(8);
  });
});
