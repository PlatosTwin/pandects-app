// @vitest-environment jsdom
import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { ExhibitEvalMetrics } from "@/components/eval-metrics/ExhibitEvalMetrics";
import { classifierEvalData, exhibitEvalData } from "./sources-methods-metrics";

afterEach(cleanup);

it("shows the actual sample size for each exhibit class, including misclassified exhibits", () => {
  render(<ExhibitEvalMetrics data={exhibitEvalData} />);
  const table = within(screen.getByRole("table", { name: "Exhibit classifier per-class metrics" }));
  expect(table.getByRole("columnheader", { name: "Actual" })).toBeTruthy();
  const row = table.getByRole("row", { name: /^M&A / });
  expect(within(row).getAllByRole("cell").map((cell) => cell.textContent))
    .toEqual(["1,580", "99.74%", "97.15%", "98.43%"]);
});

it.each(classifierEvalData.models)("keeps $title consistent with the page confusion matrix", (model) => {
  const { confusionMatrix: matrix, summary } = model;
  expect(classifierEvalData.abbreviations).toEqual(["FM", "TOC", "BDY", "SIG", "BM"]);
  expect(matrix).toHaveLength(classifierEvalData.abbreviations.length);
  const sum = (values: number[]) => values.reduce((total, value) => total + value, 0);
  const mean = (values: number[]) => sum(values) / values.length;
  const totals = matrix.map(sum);
  const correct = matrix.map((row, i) => row[i]);
  expect(matrix[2][4] + matrix[4][2]).toBeGreaterThan((sum(totals) - sum(correct)) / 2);
  const precision = correct.map((value, i) => value / sum(matrix.map((row) => row[i])));
  const recall = correct.map((value, i) => value / totals[i]);
  expect(summary.accuracy).toBeCloseTo(sum(correct) / sum(totals), 10);
  expect(summary.precision).toBeCloseTo(mean(precision), 10);
  expect(summary.recall).toBeCloseTo(mean(recall), 10);
  expect(summary.f1).toBeCloseTo(mean(precision.map((p, i) => 2 * p * recall[i] / (p + recall[i]))), 10);
});
