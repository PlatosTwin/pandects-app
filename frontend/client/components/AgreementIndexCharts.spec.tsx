// @vitest-environment jsdom
import type { ReactElement } from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { ResponsiveContainer } from "recharts";
import { afterEach, describe, expect, it } from "vitest";
import { DealTypesChart, ProcessingStatusChart } from "./AgreementIndexCharts";
import { DEAL_TYPE_COLORS } from "@/lib/chart-palette";

afterEach(cleanup);

const props = {
  describedBy: "description",
  tableId: "table",
  yearRange: { minYear: 2000, maxYear: 2026 },
  showSourceSplit: true,
};

describe("Agreement Index source labels", () => {
  it("keeps the split label inside a phone chart and gives the full dates to screen readers", async () => {
    render(
      <ResponsiveContainer width={284} height={240}>
        <ProcessingStatusChart
          {...props}
          data={[2000, 2020, 2021, 2026].map((year) => ({
            year, processed: 10, awaiting: 0, staged: 0, notPaginated: 0,
          }))}
        />
      </ResponsiveContainer>,
    );
    expect(screen.getByRole("group", { name: /DMA Corpus through 2020.*EDGAR.*2021/ })).toBeTruthy();
    const label = await screen.findByText("DMA Corpus → EDGAR from 2021");
    const box = label.parentElement!.querySelector("rect")!;
    expect(Number(box.getAttribute("x")) + Number(box.getAttribute("width"))).toBeLessThanOrEqual(284);
    expect(Number(box.getAttribute("y"))).toBeGreaterThanOrEqual(0);
  });

  it("shows both sources in the percentage view only when the chart spans the transition", async () => {
    const chart = (split: boolean) => (
      <ResponsiveContainer width={720} height={340}>
        <DealTypesChart
          {...props}
          mode="percent"
          showSourceSplit={split}
          yearRange={{ minYear: split ? 2000 : 2021, maxYear: 2026 }}
          series={[{ key: "merger", label: "Merger", dealType: "merger", color: DEAL_TYPE_COLORS.merger, total: 3 }]}
          data={[{ year: split ? 2000 : 2021, merger: 1 }, { year: 2026, merger: 2 }]}
        />
      </ResponsiveContainer>
    );
    const { rerender } = render(chart(true));
    expect(await screen.findByText("DMA Corpus through 2020 → EDGAR from 2021")).toBeTruthy();
    rerender(chart(false));
    expect(screen.queryByText(/DMA Corpus/)).toBeNull();
    expect(screen.getByRole("group").getAttribute("aria-label")).not.toContain("DMA Corpus");
  });
});

describe("Agreement Index tooltips", () => {
  const show = async (chart: ReactElement) => {
    render(<ResponsiveContainer width={720} height={340}>{chart}</ResponsiveContainer>);
    fireEvent.focus(await screen.findByRole("application"));
    const heading = await screen.findByText("Filing year 2024");
    return Array.from(heading.nextElementSibling!.children, (row) =>
      Array.from(row.querySelectorAll("span:not([aria-hidden])"), (cell) => cell.textContent));
  };

  it("names each processing status beside its count and share", async () => {
    expect(await show(
      <ProcessingStatusChart
        {...props}
        data={[{ year: 2024, processed: 7, staged: 0, awaiting: 2, notPaginated: 1 }, { year: 2025, processed: 1, staged: 0, awaiting: 0, notPaginated: 0 }]}
      />,
    )).toEqual([
      ["Complete", "7", "70.0%"],
      ["Staged", "0", "0.0%"],
      ["Awaiting validation", "2", "20.0%"],
      ["Not paginated", "1", "10.0%"],
    ]);
  });

  it.each([
    ["count", ["Merger", "3", "75.0%"], ["Tender offer", "1", "25.0%"]],
    ["percent", ["Merger", "75.0%", "3"], ["Tender offer", "25.0%", "1"]],
  ] as const)("names each deal type in the %s view", async (mode, ...rows) => {
    expect(await show(
      <DealTypesChart
        {...props}
        mode={mode}
        series={[
          { key: "merger", label: "Merger", dealType: "merger", color: DEAL_TYPE_COLORS.merger, total: 4 },
          { key: "tender", label: "Tender offer", dealType: "tender_offer", color: DEAL_TYPE_COLORS.tender_offer, total: 1 },
        ]}
        data={[{ year: 2024, merger: 3, tender: 1 }, { year: 2025, merger: 1, tender: 0 }]}
      />,
    )).toEqual(rows);
  });
});
