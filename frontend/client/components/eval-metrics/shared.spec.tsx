// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";

import { ConfusionMatrixPanel, EvalSummaryGrid, PerClassMetricsPanel } from "./shared";

afterEach(cleanup);

it("puts each wide table in a named box that the keyboard can reach and scroll", () => {
  const props = { labels: ["A", "B"], matrix: [[3, 1], [0, 4]] };
  render(
    <>
      <ConfusionMatrixPanel {...props} caption="Confusion matrix of the example model" minTableWidthClass="" />
      <PerClassMetricsPanel {...props} caption="Metrics of the example model" />
    </>,
  );
  for (const table of screen.getAllByRole("table")) {
    const name = table.querySelector("caption")?.textContent ?? "";
    const box = screen.getByRole("region", { name });
    expect(box.contains(table)).toBe(true);
    expect(box.tabIndex).toBe(0);
  }
});

it("does not set small labels in green on the green strip", () => {
  render(<EvalSummaryGrid columnsClassName="" metrics={[{ label: "Accuracy", value: "0.99" }]} />);
  expect(screen.getByText("Accuracy").className).toContain("text-muted-foreground");
});
