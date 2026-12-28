// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { ResponsiveContainer } from "recharts";
import { afterEach, describe, expect, it } from "vitest";
import { TrendsPercentLineChart, TrendsStackedShareAreaChart } from "./AgreementTrendsCharts";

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
    const chart = await screen.findByRole("application");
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
