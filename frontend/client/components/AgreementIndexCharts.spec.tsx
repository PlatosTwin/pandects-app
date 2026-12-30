// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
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
