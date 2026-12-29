// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { ResponsiveContainer } from "recharts";
import { afterEach, expect, it, vi } from "vitest";
import Leaderboards from "./Leaderboards";

vi.mock("@/hooks/use-insights", () => ({
  useCounselLeaderboards: () => {
    const firms = (counts: number[], values: number[]) => counts.map((count, i) => {
      const totals = { deal_count: count, total_transaction_value: values[i] };
      return { counsel: `Firm ${i + 1}`, ...totals, years: [{ year: 2026, ...totals }] };
    });
    // The first firm gets 40 of 239 credits, including firms in the Other band.
    const ranked = firms([40, 17, ...Array(13).fill(14)], [60, 30, ...Array(13).fill(10)]);
    const buy_side = { top_by_count: ranked, top_by_value: ranked, annual: [] };
    const small = firms([3, 2, 1], [70, 20, 10]);
    const sell_side = { top_by_count: small, top_by_value: small, annual: [] };
    return { data: { buy_side, sell_side } };
  },
}));

afterEach(cleanup);

it("explains how agreements for the same deal and missing prices affect rankings", () => {
  render(<Leaderboards />);
  expect(screen.getByText(/Each agreement counts separately/)).toBeTruthy();
  expect(screen.getByText(/Agreements without a reported price contribute only to the count/)).toBeTruthy();
  expect(screen.getAllByRole("columnheader", { name: /Agreements/ })).toHaveLength(2);
  expect(screen.getAllByRole("columnheader", { name: "Reported value" })).toHaveLength(2);
});

it.each([
  ["Buy-Side Counsel", "Count", "agreement count", "16.7% of top 15", 15],
  ["Sell-Side Counsel", "Value", "transaction value", "70.0% of top 3", 3],
] as const)("identifies the firms behind each annual share in %s by %s", async (name, metric, label, share, count) => {
  render(<ResponsiveContainer width={960} height={380}><Leaderboards /></ResponsiveContainer>);
  const panel = within(screen.getByRole("region", { name }));
  fireEvent.click(panel.getByRole("radio", { name: metric }));
  fireEvent.click(panel.getByRole("radio", { name: "Chart" }));
  fireEvent.focus(await panel.findByRole("application"));
  expect(await panel.findByText("Filing year 2026")).toBeTruthy();
  expect(panel.getByText(share)).toBeTruthy();
  const basis = panel.getByText(new RegExp(`top ${count} firms by all-time ${label}`));
  expect(basis.closest(".sr-only")).toBeNull();
  expect(panel.getByRole("img").getAttribute("aria-describedby")?.split(" ")).toContain(basis.id);
  fireEvent.click(panel.getByText("View annual values and shares"));
  const annual = within(await panel.findByRole("table"));
  expect(annual.getByRole("rowheader", { name: "2026" })).toBeTruthy();
  expect(annual.getByRole("columnheader", { name: "Firm 1" })).toBeTruthy();
  expect(annual.getByRole("cell", { name: new RegExp(share.split(" ")[0]) })).toBeTruthy();
  expect(Boolean(annual.queryByRole("columnheader", { name: /Other/ }))).toBe(count === 15);
});
