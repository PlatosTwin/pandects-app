/** Geometry checks for the transaction structure chart layout, on every example chart. */
import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

import type { TransactionChart } from "@shared/transaction-chart";

import {
  BADGE_R,
  buildChartPanels,
  entityCaption,
  panelState,
  quadraticPoint,
  type LayoutPanel,
  type Point,
  type Rect,
} from "./transaction-chart-layout";

const EXAMPLES_DIR = path.resolve(
  __dirname,
  "../../../backend/transaction_charts/examples",
);

const charts: Array<[string, TransactionChart]> = readdirSync(EXAMPLES_DIR)
  .filter((name) => name.endsWith(".json"))
  .sort()
  .map((name) => [
    name,
    JSON.parse(
      readFileSync(path.join(EXAMPLES_DIR, name), "utf8"),
    ) as TransactionChart,
  ]);

function overlaps(a: Rect, b: Rect, gap = 0): boolean {
  return (
    a.x < b.x + b.w + gap &&
    b.x < a.x + a.w + gap &&
    a.y < b.y + b.h + gap &&
    b.y < a.y + a.h + gap
  );
}

function inside(point: Point, rect: Rect, margin = 0): boolean {
  return (
    point.x > rect.x - margin &&
    point.x < rect.x + rect.w + margin &&
    point.y > rect.y - margin &&
    point.y < rect.y + rect.h + margin
  );
}

function flowSamples(flow: LayoutPanel["flows"][number]): Point[] {
  if (!flow.points) return [];
  const samples: Point[] = [];
  if (flow.control) {
    const [a, b] = flow.points;
    for (let i = 1; i < 20; i += 1)
      samples.push(quadraticPoint(a, flow.control, b, i / 20));
    return samples;
  }
  for (let i = 0; i + 1 < flow.points.length; i += 1) {
    const a = flow.points[i];
    const b = flow.points[i + 1];
    for (let step = 1; step < 20; step += 1) {
      const t = step / 20;
      samples.push({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
    }
  }
  return samples;
}

describe("transaction chart layout", () => {
  // Pins the whole layout of every example chart, so a refactor that should
  // not move anything is proved to move nothing. A deliberate layout change
  // updates these digests with `vitest -u`.
  it("lays out every example chart exactly as before", () => {
    const digests = Object.fromEntries(
      charts.map(([name, chart]) => [
        name,
        createHash("sha256").update(JSON.stringify(buildChartPanels(chart))).digest("hex"),
      ]),
    );
    expect(digests).toMatchSnapshot();
  });

  it("has example charts to check", () => {
    expect(charts.length).toBeGreaterThanOrEqual(8);
  });

  describe.each(charts)("%s", (_name, chart) => {
    const panels = buildChartPanels(chart);

    it("draws one panel per step and one after closing", () => {
      expect(panels).toHaveLength(chart.steps.length + 1);
      expect(panels.map((panel) => panel.kind)).toEqual([
        ...chart.steps.map(() => "step"),
        "post",
      ]);
      expect(panels[panels.length - 1].flows).toHaveLength(0);
    });

    it("keeps every entity inside the panel and apart from the others", () => {
      for (const panel of panels) {
        for (const node of panel.nodes) {
          expect(node.x).toBeGreaterThanOrEqual(0);
          expect(node.y).toBeGreaterThanOrEqual(0);
          expect(node.x + node.w).toBeLessThanOrEqual(panel.width);
          expect(node.y + node.h).toBeLessThanOrEqual(panel.height);
        }
        for (let a = 0; a < panel.nodes.length; a += 1) {
          for (let b = a + 1; b < panel.nodes.length; b += 1) {
            expect(
              overlaps(panel.nodes[a], panel.nodes[b], 8),
              `${panel.key}: ${panel.nodes[a].id} overlaps ${panel.nodes[b].id}`,
            ).toBe(false);
          }
        }
      }
    });

    it("puts each owner above what it owns", () => {
      for (const panel of panels) {
        const byId = new Map(panel.nodes.map((node) => [node.id, node]));
        for (const edge of panel.ownership) {
          const parent = byId.get(edge.parent);
          const child = byId.get(edge.child);
          expect(parent && child).toBeTruthy();
          if (parent && child)
            expect(parent.y + parent.h).toBeLessThan(child.y);
        }
      }
    });

    it("keeps ownership labels off the entities and off each other", () => {
      for (const panel of panels) {
        const labels = panel.ownership.flatMap((edge) =>
          edge.label ? [edge.label] : [],
        );
        for (const label of labels) {
          for (const node of panel.nodes) {
            expect(
              overlaps(label, node),
              `${panel.key}: "${label.text}" on ${node.id}`,
            ).toBe(false);
          }
        }
        for (let a = 0; a < labels.length; a += 1) {
          for (let b = a + 1; b < labels.length; b += 1) {
            expect(
              overlaps(labels[a], labels[b]),
              `${panel.key}: "${labels[a].text}" overlaps "${labels[b].text}"`,
            ).toBe(false);
          }
        }
      }
    });

    it("keeps arrow badges inside the panel, off the entities and apart", () => {
      for (const panel of panels) {
        const drawn = panel.flows.filter((flow) => flow.points);
        for (const flow of drawn) {
          expect(flow.badge.x).toBeGreaterThanOrEqual(BADGE_R);
          expect(flow.badge.y).toBeGreaterThanOrEqual(BADGE_R);
          expect(flow.badge.x).toBeLessThanOrEqual(panel.width - BADGE_R);
          expect(flow.badge.y).toBeLessThanOrEqual(panel.height - BADGE_R);
          for (const node of panel.nodes) {
            expect(
              inside(flow.badge, node),
              `${panel.key}: badge ${flow.key} on ${node.id}`,
            ).toBe(false);
          }
        }
        for (let a = 0; a < drawn.length; a += 1) {
          for (let b = a + 1; b < drawn.length; b += 1) {
            const distance = Math.hypot(
              drawn[a].badge.x - drawn[b].badge.x,
              drawn[a].badge.y - drawn[b].badge.y,
            );
            expect(
              distance,
              `${panel.key}: badges ${drawn[a].key} and ${drawn[b].key}`,
            ).toBeGreaterThanOrEqual(BADGE_R * 2);
          }
        }
      }
    });

    it("does not run an arrow through a third entity", () => {
      for (const panel of panels) {
        for (const flow of panel.flows) {
          const others = panel.nodes.filter(
            (node) => node.id !== flow.from && node.id !== flow.to,
          );
          for (const point of flowSamples(flow)) {
            for (const node of others) {
              expect(
                inside(point, node),
                `${panel.key}: arrow ${flow.key} crosses ${node.id}`,
              ).toBe(false);
            }
          }
        }
      }
    });

    it("shows every box text and ownership label in full", () => {
      for (const panel of panels) {
        for (const edge of panel.ownership) {
          if (!edge.label) continue;
          expect(edge.label.text, `${panel.key}: ${edge.key}`).toBe(
            edge.label.fullText,
          );
        }
        for (const node of panel.nodes) {
          expect(node.textLines.cut, `${panel.key}: ${node.id}`).toBe(false);
          expect(node.h).toBe(panel.nodes[0].h);
        }
      }
    });

    it("gives each arrow in a panel its own letter", () => {
      for (const panel of panels) {
        const keys = panel.flows.map((flow) => flow.key);
        expect(new Set(keys).size).toBe(keys.length);
      }
    });

    it("leaves out of the post-closing panel every entity that ceased", () => {
      const post = panels[panels.length - 1];
      const ceased = chart.entities
        .filter((entity) => entity.ceases_in)
        .map((entity) => entity.id);
      for (const id of ceased) {
        expect(post.nodes.some((node) => node.id === id)).toBe(false);
      }
      expect(post.nodes.length).toBeGreaterThan(0);
    });
  });

  it("returns an empty panel, without throwing, when no entity is left", () => {
    const [, chart] = charts[0];
    const emptied: TransactionChart = {
      ...chart,
      entities: chart.entities.map((entity) => ({
        ...entity,
        ceases_in: entity.ceases_in ?? chart.steps[chart.steps.length - 1].id,
      })),
    };
    const panels = buildChartPanels(emptied);
    const post = panels[panels.length - 1];
    expect(post.nodes).toHaveLength(0);
    expect(post.width).toBe(0);
  });

  it("shows the structure as each step begins", () => {
    const [, chart] = charts.find(([name]) => name.startsWith("d6c15dc7")) as [
      string,
      TransactionChart,
    ];
    const first = panelState(chart, 0);
    const post = panelState(chart, chart.steps.length);
    const mergerSub = chart.entities.find(
      (entity) => entity.role === "merger_sub",
    );
    expect(mergerSub).toBeTruthy();
    expect(first.entities.some((entity) => entity.id === mergerSub?.id)).toBe(
      true,
    );
    expect(post.entities.some((entity) => entity.id === mergerSub?.id)).toBe(
      false,
    );
  });

  it("shows an entity as a conversion leaves it, from the next panel on", () => {
    const [, chart] = charts.find(([name]) => name.startsWith("fd3a5351")) as [
      string,
      TransactionChart,
    ];
    const panels = buildChartPanels(chart);
    const acquiror = panels.map(
      (panel) => panel.nodes.find((node) => node.id === "acquiror")?.entity,
    );
    expect(acquiror[0]).toMatchObject({
      name: "Ascendant Digital Acquisition Corp.",
      entity_type: "company",
      jurisdiction: "Cayman Islands",
    });
    for (const entity of acquiror.slice(1)) {
      expect(entity).toMatchObject({
        name: "Beacon Street Group, Inc.",
        entity_type: "corporation",
        jurisdiction: "Delaware",
      });
    }

    const [, vmware] = charts.find(([name]) => name.startsWith("e6ef8e96")) as [
      string,
      TransactionChart,
    ];
    const company = buildChartPanels(vmware).map((panel) =>
      panel.nodes.find((node) => node.id === "company"),
    );
    const order = vmware.steps.findIndex(
      (step) => step.id === "llc_conversion",
    );
    expect(company[order]?.entity.entity_type).toBe("corporation");
    expect(company[order] && entityCaption(company[order])).toBe(
      "Verona Surviving Company",
    );
    for (const node of company.slice(order + 1)) {
      expect(node?.entity.entity_type).toBe("llc");
      expect(node && entityCaption(node)).toBe("Verona Converted LLC");
    }
  });
});
