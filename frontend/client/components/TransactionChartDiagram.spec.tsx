// @vitest-environment jsdom
/** Render contract for one transaction structure chart panel. */
import { readFileSync } from "node:fs";
import path from "node:path";

import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { TransactionChart } from "@shared/transaction-chart";

import { buildChartPanels } from "@/lib/transaction-chart-layout";

import {
  TransactionChartDiagram,
  TransactionChartLegend,
  entityCaption,
} from "./TransactionChartDiagram";

afterEach(cleanup);

const chart = JSON.parse(
  readFileSync(
    path.resolve(
      __dirname,
      "../../../backend/transaction_charts/examples/e1bb572c-7064-51f3-9e8c-7b4dbecfe4b9.json",
    ),
    "utf8",
  ),
) as TransactionChart;
const panels = buildChartPanels(chart);

describe("TransactionChartDiagram", () => {
  it("names the drawing and shows every entity of the panel", () => {
    const panel = panels[0];
    render(<TransactionChartDiagram panel={panel} label="The Offer" />);

    expect(screen.getByRole("img", { name: "The Offer" })).toBeTruthy();
    for (const node of panel.nodes) {
      expect(screen.getAllByText(node.entity.name).length).toBeGreaterThan(0);
    }
  });

  it("lists each arrow of the panel in the legend, with its letter", () => {
    const panel = panels[0];
    const { container } = render(<TransactionChartLegend panel={panel} />);

    expect(panel.flows.length).toBeGreaterThan(0);
    const text = container.textContent ?? "";
    for (const flow of panel.flows) {
      expect(text).toContain(flow.label);
    }
    expect(container.querySelectorAll("li")).toHaveLength(panel.flows.length);
  });

  it("captions an entity with the agreement's term when it has one", () => {
    const node = panels[0].nodes.find((item) => item.entity.term);
    expect(node).toBeTruthy();
    if (node) expect(entityCaption(node)).toBe(node.entity.term);
  });

  it("gives screen readers and the tooltip the full text", () => {
    const panel = panels[panels.length - 1];
    const { container } = render(
      <TransactionChartDiagram panel={panel} label="After closing" />,
    );
    const drawing = screen.getByRole("img", { name: "After closing" });
    const description = document.getElementById(
      drawing.getAttribute("aria-describedby") ?? "",
    );
    const text = description?.textContent ?? "";
    for (const node of panel.nodes) {
      expect(text).toContain(node.entity.name);
      const box = container.querySelector(`[data-entity="${node.id}"]`);
      expect(box?.getAttribute("title")).toContain(node.entity.name);
    }
    for (const edge of panel.ownership) {
      if (edge.label) expect(text).toContain(edge.label.fullText);
    }
  });
});
