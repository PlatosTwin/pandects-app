// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { ResponsiveContainer } from "recharts";
import { afterEach, describe, expect, it } from "vitest";
import { TrendsMedianBandChart, TrendsPercentLineChart, TrendsStackedShareAreaChart } from "./AgreementTrendsCharts";

afterEach(cleanup);

const props = { ariaLabel: "Sector trend", describedBy: "description", tableId: "table" };

describe("Trends chart tooltips", () => {
  it("identifies the filing year of the selected concentration percentage between axis labels", async () => {
    render(
      <ResponsiveContainer width={720} height={340}>
        <TrendsPercentLineChart
          {...props}
          lineColor="blue"
          data={[{ year: 2020, share: 60 }, { year: 2021, share: 63 }]}
        />
      </ResponsiveContainer>,
    );
    // The Tab stop has the chart's name. It is not inside an image, which would hide it.
    const chart = await screen.findByRole("application", { name: /^Sector trend/ });
    expect(chart.getAttribute("tabindex")).toBe("0");
    expect(chart.closest('[role="img"]')).toBeNull();
    fireEvent.focus(chart);
    fireEvent.keyDown(chart, { key: "ArrowRight" });
    expect(await screen.findByText("63.0%")).toBeTruthy();
    expect(screen.getByText("Filing year 2021")).toBeTruthy();
  });

  it("shows the filing year once when the tooltip lists multiple series", async () => {
    render(
      <ResponsiveContainer width={720} height={340}>
        <TrendsStackedShareAreaChart
          {...props}
          data={[{ year: 2020, a: 30, b: 70 }, { year: 2021, a: 20, b: 80 }]}
          series={[{ key: "a", label: "A", color: "blue" }, { key: "b", label: "B", color: "red" }]}
          valueFormatter={String}
        />
      </ResponsiveContainer>,
    );
    fireEvent.focus(await screen.findByRole("application"));
    expect(await screen.findByText("Filing year 2020")).toBeTruthy();
    expect(screen.getByText("A", { selector: "span" })).toBeTruthy();
    expect(screen.getByText("B", { selector: "span" })).toBeTruthy();
  });
});

describe("Trends source marker", () => {
  const median = { public_low: 1, public_band: 1, public_median: 2, private_low: 1, private_band: 1, private_median: 2 };
  const charts = (years: number[]) => [
    <TrendsStackedShareAreaChart
      key="mix"
      {...props}
      data={years.map((year) => ({ year, a: 30, b: 70 }))}
      series={[{ key: "a", label: "A", color: "blue" }, { key: "b", label: "B", color: "red" }]}
      valueFormatter={String}
    />,
    <TrendsMedianBandChart key="size" {...props} data={years.map((year) => ({ year, ...median }))} valueFormatter={String} />,
    <TrendsPercentLineChart key="sector" {...props} lineColor="blue" data={years.map((year) => ({ year, share: 60 }))} />,
  ];
  const show = (years: number[]) => render(
    <>{charts(years).map((chart) => <ResponsiveContainer key={chart.key} width={720} height={340}>{chart}</ResponsiveContainer>)}</>,
  );

  it("marks the change of source on every chart whose years cross it", async () => {
    show([2019, 2020, 2021, 2022]);
    expect(await screen.findAllByText("DMA Corpus through 2020 → EDGAR from 2021")).toHaveLength(3);
    expect(screen.getAllByRole("group", { name: /Sector trend The dashed line separates the DMA Corpus through 2020/ })).toHaveLength(3);
  });

  it("leaves the marker out when all the years come from one source", async () => {
    show([2021, 2022]);
    expect(await screen.findAllByRole("group", { name: "Sector trend" })).toHaveLength(3);
    expect(screen.queryByText(/DMA Corpus/)).toBeNull();
  });
});
