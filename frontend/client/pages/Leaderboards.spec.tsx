// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { ResponsiveContainer } from "recharts";
import { afterEach, expect, it, vi } from "vitest";
import { CHART_NEUTRAL_SERIES_COLOR, CHART_SERIES_PALETTE } from "@/lib/chart-palette";
import Leaderboards from "./Leaderboards";

const build = vi.hoisted(() => ({ years: [2026] }));
vi.mock("@/hooks/use-insights", () => ({
  useCounselLeaderboards: () => {
    const firms = (counts: number[], values: number[]) => counts.map((count, i) => {
      const totals = { deal_count: count, total_transaction_value: values[i] };
      return { counsel: `Firm ${i + 1}`, ...totals, years: build.years.map((year) => ({ year, ...totals })) };
    });
    // The first firm gets 40 of 239 credits, including firms in the Other band.
    const ranked = firms([40, 17, ...Array(13).fill(14)], [60, 30, ...Array(13).fill(10)]);
    const annual = ranked.map(({ counsel, deal_count, total_transaction_value }) =>
      ({ counsel, deal_count, total_transaction_value }));
    const buy_side = {
      top_by_count: ranked, top_by_value: ranked,
      annual: [{ year: 2026, top_by_count: annual, top_by_value: annual }],
    };
    const small = firms([3, 2, 1], [70, 20, 10]);
    const sell_side = { top_by_count: small, top_by_value: small, annual: [] };
    return { data: { buy_side, sell_side } };
  },
}));

afterEach(() => {
  build.years = [2026];
  cleanup();
  vi.unstubAllGlobals();
});

it("explains how agreements for the same deal and missing prices affect rankings", () => {
  render(<Leaderboards />);
  expect(screen.getByText(/Each agreement counts separately/)).toBeTruthy();
  expect(screen.getByText(/Agreements without a reported price contribute only to the count/)).toBeTruthy();
  expect(screen.getAllByRole("columnheader", { name: /Agreements/ })).toHaveLength(2);
  expect(screen.getAllByRole("columnheader", { name: "Reported value" })).toHaveLength(2);
});

it("keeps the rankings on phones and offers annual shares of the all-time leaders without a chart", async () => {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: query === "(max-width: 767px)",
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
  render(<Leaderboards />);
  const buy = within(screen.getByRole("region", { name: "Buy-side counsel" }));
  expect(buy.queryByRole("radio", { name: "Chart" })).toBeNull();
  fireEvent.click(buy.getByRole("radio", { name: "2026" }));
  expect(buy.getByRole("table", { name: "Buy-side counsel, 2026" })).toBeTruthy();
  fireEvent.click(buy.getByText("View annual values and shares"));
  const annual = within(await buy.findByRole("table", { name: /top 15 firms by all-time agreement count/ }));
  expect(annual.getByRole("columnheader", { name: "Other (ranks 8–15)" })).toBeTruthy();
  expect(annual.getByRole("cell", { name: "40 (16.7%)" })).toBeTruthy();
  expect(annual.getByRole("cell", { name: "112 (46.9%)" })).toBeTruthy();
  fireEvent.click(buy.getByRole("radio", { name: "Value" }));
  expect(buy.getByRole("table", { name: /top 15 firms by all-time transaction value/ })).toBeTruthy();
  expect(buy.getByRole("cell", { name: "$60 (27.3%)" })).toBeTruthy();
  const sell = within(screen.getByRole("region", { name: "Sell-side counsel" }));
  fireEvent.click(sell.getByText("View annual values and shares"));
  expect(await sell.findByRole("cell", { name: "3 (50.0%)" })).toBeTruthy();
  expect(screen.queryByRole("application")).toBeNull();
});

it.each([
  ["Buy-side counsel", "Count", "agreement count", "16.7% of top 15", 15],
  ["Sell-side counsel", "Value", "transaction value", "70.0% of top 3", 3],
] as const)("identifies the firms behind each annual share in %s by %s", async (name, metric, label, share, count) => {
  render(<ResponsiveContainer width={960} height={380}><Leaderboards /></ResponsiveContainer>);
  const panel = within(screen.getByRole("region", { name }));
  fireEvent.click(panel.getByRole("radio", { name: metric }));
  fireEvent.click(panel.getByRole("radio", { name: "Chart" }));
  fireEvent.focus(await panel.findByRole("application"));
  expect(await panel.findByText("Filing year 2026")).toBeTruthy();
  expect(panel.getByText((_, element) => element?.tagName === "SPAN" && element.textContent === share)).toBeTruthy();
  const basis = panel.getByText(new RegExp(`top ${count} firms by all-time ${label}`));
  expect(basis.closest(".sr-only")).toBeNull();
  expect(panel.getByRole("group", { name: /stacked area chart/ }).getAttribute("aria-describedby")?.split(" ")).toContain(basis.id);
  fireEvent.click(panel.getByText("View annual values and shares"));
  const annual = within(await panel.findByRole("table"));
  expect(annual.getByRole("rowheader", { name: "2026" })).toBeTruthy();
  expect(annual.getByRole("columnheader", { name: "Firm 1" })).toBeTruthy();
  expect(annual.getByRole("cell", { name: new RegExp(share.split(" ")[0]) })).toBeTruthy();
  expect(Boolean(annual.queryByRole("columnheader", { name: /Other/ }))).toBe(count === 15);
});

it("gives each tooltip row its firm's colour and marks the change of source", async () => {
  build.years = [2019, 2020, 2021, 2022];
  render(<ResponsiveContainer width={960} height={380}><Leaderboards /></ResponsiveContainer>);
  const panel = within(screen.getByRole("region", { name: "Buy-side counsel" }));
  fireEvent.click(panel.getByRole("radio", { name: "Chart" }));
  fireEvent.focus(await panel.findByRole("application"));
  const tooltip = (await panel.findByText("Filing year 2019")).parentElement!;
  const swatches = [...tooltip.querySelectorAll<HTMLElement>('span[aria-hidden="true"]')]
    .map((swatch) => swatch.style.backgroundColor);
  expect(swatches).toEqual([...CHART_SERIES_PALETTE.slice(0, 7), CHART_NEUTRAL_SERIES_COLOR]);
  expect(panel.getByText("DMA Corpus through 2020 → EDGAR from 2021")).toBeTruthy();
});
