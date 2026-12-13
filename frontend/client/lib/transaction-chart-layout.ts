/**
 * Layout for transaction structure charts.
 *
 * The stored chart holds facts only. This module turns it into panels: one per
 * step (the structure as the step begins, with the step's actions and
 * consideration as arrows) and one for the post-closing structure. Each panel
 * is a layered drawing: owners above what they own, the acquirer side on the
 * left and the target side on the right.
 *
 * Everything here is pure geometry, so it is tested without a DOM.
 */
import type {
  ActionKind,
  ChartEntity,
  ChartStep,
  ConsiderationKind,
  EntityRole,
  TransactionChart,
} from "@shared/transaction-chart";

export const NODE_W = 184;
export const NODE_H = 84;
export const H_GAP = 60;
export const V_GAP = 76;
export const PANEL_PAD = 24;
export const BADGE_R = 10;
const DUMMY_W = 20;
const LABEL_H = 18;
const LABEL_MAX_CHARS = 24;
const LABEL_CHAR_W = 6;

export interface Point {
  x: number;
  y: number;
}

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export type EntitySide = "acquirer" | "target" | "neutral";

const ACQUIRER_ROLES: ReadonlySet<EntityRole> = new Set([
  "acquirer",
  "acquirer_parent",
  "acquirer_holders",
  "merger_sub",
  "spac",
  "spac_holders",
  "sponsor",
  "investor",
]);
const TARGET_ROLES: ReadonlySet<EntityRole> = new Set([
  "target",
  "target_holders",
  "seller",
  "target_subsidiary",
  "operating_company",
]);

export function entitySide(role: EntityRole): EntitySide {
  if (ACQUIRER_ROLES.has(role)) return "acquirer";
  if (TARGET_ROLES.has(role)) return "target";
  return "neutral";
}

const SIDE_SCORE: Record<EntitySide, number> = {
  acquirer: 0,
  neutral: 1,
  target: 2,
};

export interface LayoutNode extends Rect {
  id: string;
  entity: ChartEntity;
  side: EntitySide;
  /** The entity merges out or leaves the structure in this panel's step. */
  leaving: boolean;
  /** The agreement's term for this entity as survivor of an earlier merger. */
  survivorTerm: string | null;
}

export interface LayoutLabel extends Rect {
  text: string;
  fullText: string;
}

export interface LayoutOwnershipEdge {
  key: string;
  parent: string;
  child: string;
  /** Orthogonal polyline from the parent's bottom to the child's top. */
  points: Point[];
  label: LayoutLabel | null;
}

export interface LayoutFlow {
  /** Badge letter, unique in the panel: "A", "B", … */
  key: string;
  type: "action" | "consideration";
  kind: ActionKind | ConsiderationKind;
  from: string;
  to: string;
  label: string;
  /** Polyline, or a quadratic curve when `control` is set. Null for a self action. */
  points: Point[] | null;
  control: Point | null;
  badge: Point;
}

export interface LayoutPanel {
  key: string;
  kind: "step" | "post";
  step: ChartStep | null;
  nodes: LayoutNode[];
  ownership: LayoutOwnershipEdge[];
  flows: LayoutFlow[];
  width: number;
  height: number;
}

interface PanelEdge {
  parent: string;
  child: string;
  label: string | null;
}

interface RawFlow {
  type: "action" | "consideration";
  kind: ActionKind | ConsiderationKind;
  from: string;
  to: string;
  label: string;
}

/** Entities and ownership edges of panel `panel`; `steps.length` is post-closing. */
export function panelState(
  chart: TransactionChart,
  panel: number,
): { entities: ChartEntity[]; edges: PanelEdge[] } {
  const stepIndex = new Map(chart.steps.map((step, index) => [step.id, index]));
  const indexOf = (stepId: string | null, fallback: number) =>
    stepId === null ? fallback : (stepIndex.get(stepId) ?? fallback);
  const entities = chart.entities.filter((entity) => {
    const first = indexOf(entity.formed_in, 0);
    const last = indexOf(entity.ceases_in, Number.POSITIVE_INFINITY);
    return first <= panel && panel <= last;
  });
  const present = new Set(entities.map((entity) => entity.id));
  const edges = chart.ownership
    .filter((edge) => {
      const start =
        edge.from_step === null ? 0 : indexOf(edge.from_step, 0) + 1;
      const end = indexOf(edge.until_step, Number.POSITIVE_INFINITY);
      return (
        start <= panel &&
        panel <= end &&
        present.has(edge.parent) &&
        present.has(edge.child)
      );
    })
    .map((edge) => ({
      parent: edge.parent,
      child: edge.child,
      label: edge.label,
    }));
  return { entities, edges };
}

// ── Layering ──────────────────────────────────────────────────────────────

function topologicalOrder(ids: string[], edges: PanelEdge[]): string[] {
  const incoming = new Map(ids.map((id) => [id, 0]));
  for (const edge of edges)
    incoming.set(edge.child, (incoming.get(edge.child) ?? 0) + 1);
  const queue = ids.filter((id) => incoming.get(id) === 0);
  const order: string[] = [];
  while (queue.length > 0) {
    const id = queue.shift() as string;
    order.push(id);
    for (const edge of edges) {
      if (edge.parent !== id) continue;
      const left = (incoming.get(edge.child) ?? 0) - 1;
      incoming.set(edge.child, left);
      if (left === 0) queue.push(edge.child);
    }
  }
  // A validated chart has no cycle. If one slips through, keep every node.
  for (const id of ids) if (!order.includes(id)) order.push(id);
  return order;
}

function isAncestor(
  edges: PanelEdge[],
  ancestor: string,
  node: string,
): boolean {
  const stack = [ancestor];
  const seen = new Set<string>();
  while (stack.length > 0) {
    const current = stack.pop() as string;
    if (seen.has(current)) continue;
    seen.add(current);
    for (const edge of edges) {
      if (edge.parent !== current) continue;
      if (edge.child === node) return true;
      stack.push(edge.child);
    }
  }
  return false;
}

interface Alignment {
  from: string;
  to: string;
  /** How many more rows the panel may get to make this pair level. */
  maxExtraRows: number;
}

function assignLayers(
  ids: string[],
  edges: PanelEdge[],
  alignments: Alignment[],
): Map<string, number> {
  const order = topologicalOrder(ids, edges);
  const compute = (minLayer: Map<string, number>) => {
    const layer = new Map<string, number>();
    for (const id of order) {
      let value = minLayer.get(id) ?? 0;
      for (const edge of edges) {
        if (edge.child === id)
          value = Math.max(value, (layer.get(edge.parent) ?? 0) + 1);
      }
      layer.set(id, value);
    }
    // Pull each owner down to sit right above its nearest child.
    for (const id of [...order].reverse()) {
      if (minLayer.has(id)) continue;
      const childLayers = edges
        .filter((edge) => edge.parent === id)
        .map((edge) => layer.get(edge.child) as number);
      if (childLayers.length === 0) continue;
      layer.set(
        id,
        Math.max(layer.get(id) as number, Math.min(...childLayers) - 1),
      );
    }
    // Close any row that the steps above left empty.
    const used = [...new Set(layer.values())].sort((x, y) => x - y);
    for (const [id, value] of layer) layer.set(id, used.indexOf(value));
    return layer;
  };
  const rows = (layer: Map<string, number>) =>
    Math.max(0, ...layer.values()) + 1;

  let minLayer = new Map<string, number>();
  let layer = compute(minLayer);
  const baseRows = rows(layer);
  const level: Array<[string, string]> = [];
  // Put the two ends of a merger, and of other arrows when it costs little,
  // on one row, so the arrow is level.
  for (const pair of alignments) {
    if (!layer.has(pair.from) || !layer.has(pair.to) || pair.from === pair.to)
      continue;
    if (layer.get(pair.from) === layer.get(pair.to)) {
      level.push([pair.from, pair.to]);
      continue;
    }
    if (
      isAncestor(edges, pair.from, pair.to) ||
      isAncestor(edges, pair.to, pair.from)
    )
      continue;
    const trial = new Map(minLayer);
    const row = Math.max(
      layer.get(pair.from) as number,
      layer.get(pair.to) as number,
    );
    trial.set(pair.from, Math.max(row, trial.get(pair.from) ?? 0));
    trial.set(pair.to, Math.max(row, trial.get(pair.to) ?? 0));
    const next = compute(trial);
    const keepsEarlier = level.every(([x, y]) => next.get(x) === next.get(y));
    if (
      next.get(pair.from) === next.get(pair.to) &&
      keepsEarlier &&
      rows(next) <= baseRows + pair.maxExtraRows
    ) {
      minLayer = trial;
      layer = next;
      level.push([pair.from, pair.to]);
    }
  }
  return layer;
}

// ── Ordering and coordinates ──────────────────────────────────────────────

interface Slot {
  id: string;
  dummy: boolean;
  w: number;
  layer: number;
  rank: number;
  group: number;
  cx: number;
  up: string[];
  down: string[];
}

/** Least-squares positions that keep the order and the minimum spacing. */
function placeInOrder(desired: number[], separation: number[]): number[] {
  // separation[i] is the minimum distance between item i-1 and item i.
  const offsets: number[] = [];
  let total = 0;
  for (let i = 0; i < desired.length; i += 1) {
    total += i === 0 ? 0 : separation[i];
    offsets.push(total);
  }
  // Pool adjacent violators on desired - offset.
  const blocks: Array<{ sum: number; count: number }> = [];
  for (let i = 0; i < desired.length; i += 1) {
    blocks.push({ sum: desired[i] - offsets[i], count: 1 });
    while (blocks.length > 1) {
      const last = blocks[blocks.length - 1];
      const previous = blocks[blocks.length - 2];
      if (previous.sum / previous.count <= last.sum / last.count) break;
      previous.sum += last.sum;
      previous.count += last.count;
      blocks.pop();
    }
  }
  const result: number[] = [];
  for (const block of blocks) {
    for (let i = 0; i < block.count; i += 1) {
      result.push(block.sum / block.count + offsets[result.length]);
    }
  }
  return result;
}

function mean(values: number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

// ── Geometry helpers ──────────────────────────────────────────────────────

function center(rect: Rect): Point {
  return { x: rect.x + rect.w / 2, y: rect.y + rect.h / 2 };
}

function rectsOverlap(a: Rect, b: Rect, margin = 0): boolean {
  return (
    a.x < b.x + b.w + margin &&
    b.x < a.x + a.w + margin &&
    a.y < b.y + b.h + margin &&
    b.y < a.y + a.h + margin
  );
}

function pointInRect(point: Point, rect: Rect, margin = 0): boolean {
  return (
    point.x > rect.x - margin &&
    point.x < rect.x + rect.w + margin &&
    point.y > rect.y - margin &&
    point.y < rect.y + rect.h + margin
  );
}

/** Where the ray from the center of `rect` toward `toward` leaves the rect. */
function exitPoint(
  rect: Rect,
  toward: Point,
  from: Point = center(rect),
): Point {
  const dx = toward.x - from.x;
  const dy = toward.y - from.y;
  if (dx === 0 && dy === 0) return from;
  let t = Number.POSITIVE_INFINITY;
  if (dx > 0) t = Math.min(t, (rect.x + rect.w - from.x) / dx);
  if (dx < 0) t = Math.min(t, (rect.x - from.x) / dx);
  if (dy > 0) t = Math.min(t, (rect.y + rect.h - from.y) / dy);
  if (dy < 0) t = Math.min(t, (rect.y - from.y) / dy);
  return { x: from.x + dx * t, y: from.y + dy * t };
}

export function quadraticPoint(
  a: Point,
  control: Point,
  b: Point,
  t: number,
): Point {
  const u = 1 - t;
  return {
    x: u * u * a.x + 2 * u * t * control.x + t * t * b.x,
    y: u * u * a.y + 2 * u * t * control.y + t * t * b.y,
  };
}

function polylinePoint(points: Point[], t: number): Point {
  const lengths: number[] = [];
  let total = 0;
  for (let i = 1; i < points.length; i += 1) {
    const length = Math.hypot(
      points[i].x - points[i - 1].x,
      points[i].y - points[i - 1].y,
    );
    lengths.push(length);
    total += length;
  }
  let remaining = total * t;
  for (let i = 0; i < lengths.length; i += 1) {
    if (remaining <= lengths[i] || i === lengths.length - 1) {
      const ratio = lengths[i] === 0 ? 0 : remaining / lengths[i];
      return {
        x: points[i].x + (points[i + 1].x - points[i].x) * ratio,
        y: points[i].y + (points[i + 1].y - points[i].y) * ratio,
      };
    }
    remaining -= lengths[i];
  }
  return points[0];
}

function flowPoint(
  flow: { points: Point[]; control: Point | null },
  t: number,
): Point {
  if (flow.control) {
    return quadraticPoint(
      flow.points[0],
      flow.control,
      flow.points[flow.points.length - 1],
      t,
    );
  }
  return polylinePoint(flow.points, t);
}

function segmentHitsRect(
  a: Point,
  b: Point,
  rect: Rect,
  margin: number,
): boolean {
  const steps = Math.max(8, Math.ceil(Math.hypot(b.x - a.x, b.y - a.y) / 8));
  for (let i = 0; i <= steps; i += 1) {
    const point = {
      x: a.x + ((b.x - a.x) * i) / steps,
      y: a.y + ((b.y - a.y) * i) / steps,
    };
    if (pointInRect(point, rect, margin)) return true;
  }
  return false;
}

// ── Panel layout ──────────────────────────────────────────────────────────

function layoutPanel(
  key: string,
  kind: "step" | "post",
  step: ChartStep | null,
  entities: ChartEntity[],
  edges: PanelEdge[],
  rawFlows: RawFlow[],
  survivorTerms: Map<string, string>,
  leaving: Set<string>,
): LayoutPanel {
  // The validator rejects a chart with an empty panel; never crash on one.
  if (entities.length === 0) {
    return {
      key,
      kind,
      step,
      nodes: [],
      ownership: [],
      flows: [],
      width: 0,
      height: 0,
    };
  }
  const ids = entities.map((entity) => entity.id);
  const entityIndex = new Map(ids.map((id, index) => [id, index]));
  const entityById = new Map(entities.map((entity) => [entity.id, entity]));
  const sideScore = (id: string) =>
    SIDE_SCORE[entitySide((entityById.get(id) as ChartEntity).role)];

  const alignmentRank = (flow: RawFlow) =>
    flow.type === "consideration" ? 2 : flow.kind === "merger" ? 0 : 1;
  const alignments: Alignment[] = [...rawFlows]
    .sort((a, b) => alignmentRank(a) - alignmentRank(b))
    .map((flow) => ({
      from: flow.from,
      to: flow.to,
      maxExtraRows: [2, 1, 0][alignmentRank(flow)],
    }));
  const layerOf = assignLayers(ids, edges, alignments);

  // Connected groups keep together; the acquirer side goes left.
  const groupOf = new Map(ids.map((id) => [id, id]));
  const find = (id: string): string => {
    let root = id;
    while (groupOf.get(root) !== root) root = groupOf.get(root) as string;
    groupOf.set(id, root);
    return root;
  };
  for (const edge of edges) groupOf.set(find(edge.parent), find(edge.child));
  const groupMembers = new Map<string, string[]>();
  for (const id of ids) {
    const root = find(id);
    groupMembers.set(root, [...(groupMembers.get(root) ?? []), id]);
  }
  const groupOrder = [...groupMembers.entries()]
    .map(([root, members]) => ({
      root,
      score: mean(members.map(sideScore)),
      size: members.length,
      first: Math.min(...members.map((id) => entityIndex.get(id) as number)),
    }))
    // The largest group of each side sits next to the other side, so the
    // arrows between the two sides stay short; small groups go outside.
    .sort(
      (a, b) =>
        a.score - b.score ||
        (a.score < 1 ? a.size - b.size : b.size - a.size) ||
        a.first - b.first,
    );
  const groupRank = new Map(
    groupOrder.map((group, index) => [group.root, index]),
  );

  // Depth-first rank: an owner, then what it owns.
  const rank = new Map<string, number>();
  const bySideThenIndex = (a: string, b: string) =>
    sideScore(a) - sideScore(b) ||
    (entityIndex.get(a) as number) - (entityIndex.get(b) as number);
  const visit = (id: string) => {
    if (rank.has(id)) return;
    rank.set(id, rank.size);
    edges
      .filter((edge) => edge.parent === id)
      .map((edge) => edge.child)
      .sort(bySideThenIndex)
      .forEach(visit);
  };
  const hasParent = new Set(edges.map((edge) => edge.child));
  ids
    .filter((id) => !hasParent.has(id))
    .sort(bySideThenIndex)
    .forEach(visit);
  ids.forEach(visit);

  // Slots: one per entity, plus a narrow one per row that a long edge crosses.
  const slots = new Map<string, Slot>();
  for (const id of ids) {
    slots.set(id, {
      id,
      dummy: false,
      w: NODE_W,
      layer: layerOf.get(id) as number,
      rank: rank.get(id) as number,
      group: groupRank.get(find(id)) as number,
      cx: 0,
      up: [],
      down: [],
    });
  }
  const chains: Array<{ edge: PanelEdge; path: string[] }> = [];
  edges.forEach((edge, edgeIndex) => {
    const from = layerOf.get(edge.parent) as number;
    const to = layerOf.get(edge.child) as number;
    const path = [edge.parent];
    for (let layer = from + 1; layer < to; layer += 1) {
      const id = `__dummy_${edgeIndex}_${layer}`;
      slots.set(id, {
        id,
        dummy: true,
        w: DUMMY_W,
        layer,
        rank: (rank.get(edge.parent) as number) + 0.5,
        group: groupRank.get(find(edge.parent)) as number,
        cx: 0,
        up: [],
        down: [],
      });
      path.push(id);
    }
    path.push(edge.child);
    for (let i = 1; i < path.length; i += 1) {
      (slots.get(path[i - 1]) as Slot).down.push(path[i]);
      (slots.get(path[i]) as Slot).up.push(path[i - 1]);
    }
    chains.push({ edge, path });
  });

  const layerCount =
    Math.max(0, ...[...slots.values()].map((slot) => slot.layer)) + 1;
  const layers: Slot[][] = Array.from({ length: layerCount }, () => []);
  for (const slot of slots.values()) layers[slot.layer].push(slot);
  for (const layer of layers)
    layer.sort((a, b) => a.group - b.group || a.rank - b.rank);

  // Barycenter sweeps reduce crossings inside each group.
  const position = () => {
    const index = new Map<string, number>();
    for (const layer of layers)
      layer.forEach((slot, i) => index.set(slot.id, i));
    return index;
  };
  for (let sweep = 0; sweep < 4; sweep += 1) {
    const downward = sweep % 2 === 0;
    const sequence = downward ? layers.slice(1) : layers.slice(0, -1).reverse();
    for (const layer of sequence) {
      const index = position();
      const weight = new Map<string, number>();
      layer.forEach((slot, i) => {
        const neighbors = downward ? slot.up : slot.down;
        weight.set(
          slot.id,
          neighbors.length > 0
            ? mean(neighbors.map((id) => index.get(id) as number))
            : i,
        );
      });
      const before = layer.map((slot) => slot.id);
      layer.sort(
        (a, b) =>
          a.group - b.group ||
          (weight.get(a.id) as number) - (weight.get(b.id) as number) ||
          before.indexOf(a.id) - before.indexOf(b.id),
      );
    }
  }

  // Bring the two ends of a same-row arrow next to each other when that adds
  // no crossing of ownership lines, so the arrow does not pass a third entity.
  const crossings = () => {
    const index = position();
    let count = 0;
    for (const layer of layers.slice(1)) {
      const lines = layer.flatMap((slot) =>
        slot.up.map((id) => [
          index.get(id) as number,
          index.get(slot.id) as number,
        ]),
      );
      for (let a = 0; a < lines.length; a += 1) {
        for (let b = a + 1; b < lines.length; b += 1) {
          if ((lines[a][0] - lines[b][0]) * (lines[a][1] - lines[b][1]) < 0)
            count += 1;
        }
      }
    }
    return count;
  };
  const moveToward = (moving: string, anchor: string) => {
    const layer = layers[(slots.get(moving) as Slot).layer];
    const from = layer.findIndex((slot) => slot.id === moving);
    const to = layer.findIndex((slot) => slot.id === anchor);
    const direction = to > from ? 1 : -1;
    let target = from;
    while (
      target + direction !== to &&
      layer[target + direction].group === layer[from].group
    ) {
      target += direction;
    }
    if (target === from) return;
    const before = crossings();
    const [slot] = layer.splice(from, 1);
    layer.splice(target, 0, slot);
    if (crossings() > before) {
      layer.splice(target, 1);
      layer.splice(from, 0, slot);
    }
  };
  for (const pair of alignments) {
    if (pair.from === pair.to) continue;
    if (layerOf.get(pair.from) !== layerOf.get(pair.to)) continue;
    moveToward(pair.from, pair.to);
    moveToward(pair.to, pair.from);
  }

  // Horizontal positions: start packed, then pull toward owners and owned.
  const separationOf = (layer: Slot[]) =>
    layer.map((slot, i) =>
      i === 0
        ? 0
        : (layer[i - 1].w + slot.w) / 2 +
          (slot.dummy || layer[i - 1].dummy ? H_GAP / 2 : H_GAP),
    );
  for (const layer of layers) {
    const separation = separationOf(layer);
    let x = 0;
    layer.forEach((slot, i) => {
      x += separation[i];
      slot.cx = x;
    });
    const shift = (layer[0].cx + layer[layer.length - 1].cx) / 2;
    for (const slot of layer) slot.cx -= shift;
  }
  for (let pass = 0; pass < 8; pass += 1) {
    const downward = pass % 2 === 0;
    const sequence = downward ? layers : [...layers].reverse();
    for (const layer of sequence) {
      const desired = layer.map((slot) => {
        const neighbors = downward ? slot.up : slot.down;
        return neighbors.length > 0
          ? mean(neighbors.map((id) => (slots.get(id) as Slot).cx))
          : slot.cx;
      });
      placeInOrder(desired, separationOf(layer)).forEach((cx, i) => {
        layer[i].cx = cx;
      });
    }
  }
  const minLeft = Math.min(
    ...[...slots.values()].map((slot) => slot.cx - slot.w / 2),
  );
  for (const slot of slots.values())
    slot.cx = Math.round(slot.cx - minLeft + PANEL_PAD);

  const layerTop = (layer: number) => PANEL_PAD + layer * (NODE_H + V_GAP);
  const nodes: LayoutNode[] = entities.map((entity) => {
    const slot = slots.get(entity.id) as Slot;
    return {
      id: entity.id,
      entity,
      side: entitySide(entity.role),
      x: slot.cx - NODE_W / 2,
      y: layerTop(slot.layer),
      w: NODE_W,
      h: NODE_H,
      leaving: leaving.has(entity.id),
      survivorTerm: survivorTerms.get(entity.id) ?? null,
    };
  });
  const nodeById = new Map(nodes.map((node) => [node.id, node]));
  let width =
    Math.max(...[...slots.values()].map((slot) => slot.cx + slot.w / 2)) +
    PANEL_PAD;
  let height = layerTop(layerCount - 1) + NODE_H + PANEL_PAD;

  // ── Ownership edges ──────────────────────────────────────────────────────
  // Each edge has its own port on the owner's bottom and on the child's top.
  const portX = new Map<string, number>();
  for (const slot of slots.values()) {
    if (slot.dummy) continue;
    const spread = (neighbors: string[], side: "top" | "bottom") => {
      const sorted = [...neighbors].sort(
        (a, b) => (slots.get(a) as Slot).cx - (slots.get(b) as Slot).cx,
      );
      sorted.forEach((neighbor, i) => {
        portX.set(
          `${slot.id}|${side}|${neighbor}`,
          slot.cx - slot.w / 2 + (slot.w * (i + 1)) / (sorted.length + 1),
        );
      });
    };
    spread(slot.up, "top");
    spread(slot.down, "bottom");
  }
  const within = (x: number, slot: Slot) =>
    x >= slot.cx - slot.w / 2 + 14 && x <= slot.cx + slot.w / 2 - 14;

  const gapLanes = new Map<number, number>();
  const segments: Array<{
    chain: number;
    gap: number;
    from: Point;
    to: Point;
    lane: number;
  }> = [];
  chains.forEach((chain, chainIndex) => {
    for (let i = 1; i < chain.path.length; i += 1) {
      const upper = slots.get(chain.path[i - 1]) as Slot;
      const lower = slots.get(chain.path[i]) as Slot;
      let fromX = upper.dummy
        ? upper.cx
        : (portX.get(`${upper.id}|bottom|${lower.id}`) as number);
      let toX = lower.dummy
        ? lower.cx
        : (portX.get(`${lower.id}|top|${upper.id}`) as number);
      // Straighten the line when one end has a single port to move.
      if (!lower.dummy && lower.up.length === 1 && within(fromX, lower))
        toX = fromX;
      else if (!upper.dummy && upper.down.length === 1 && within(toX, upper))
        fromX = toX;
      const fromY = upper.dummy
        ? layerTop(upper.layer) + NODE_H / 2
        : layerTop(upper.layer) + NODE_H;
      const toY = lower.dummy
        ? layerTop(lower.layer) + NODE_H / 2
        : layerTop(lower.layer);
      let lane = -1;
      if (Math.abs(fromX - toX) >= 1) {
        lane = gapLanes.get(upper.layer) ?? 0;
        gapLanes.set(upper.layer, lane + 1);
      }
      segments.push({
        chain: chainIndex,
        gap: upper.layer,
        from: { x: fromX, y: fromY },
        to: { x: toX, y: toY },
        lane,
      });
    }
  });

  const labels: LayoutLabel[] = [];
  const ownership: LayoutOwnershipEdge[] = chains.map((chain, chainIndex) => {
    const points: Point[] = [];
    const push = (point: Point) => {
      const last = points[points.length - 1];
      if (!last || last.x !== point.x || last.y !== point.y) points.push(point);
    };
    for (const segment of segments.filter(
      (item) => item.chain === chainIndex,
    )) {
      push(segment.from);
      if (segment.lane >= 0) {
        const lanes = gapLanes.get(segment.gap) as number;
        const gapTop = layerTop(segment.gap) + NODE_H;
        const laneY = Math.round(
          gapTop + 12 + ((segment.lane + 0.5) * 30) / lanes,
        );
        push({ x: segment.from.x, y: laneY });
        push({ x: segment.to.x, y: laneY });
      }
      push(segment.to);
    }
    let label: LayoutLabel | null = null;
    if (chain.edge.label) {
      const fullText = chain.edge.label;
      const text =
        fullText.length > LABEL_MAX_CHARS
          ? `${fullText.slice(0, LABEL_MAX_CHARS - 1).trimEnd()}…`
          : fullText;
      const w = Math.round(text.length * LABEL_CHAR_W + 14);
      // The label sits at the end of the line with fewer neighbors: under the
      // owner when the child has several owners, else above the child.
      const owner = slots.get(chain.edge.parent) as Slot;
      const owned = slots.get(chain.edge.child) as Slot;
      const atOwner = owned.up.length > 1 && owner.down.length === 1;
      const anchor = atOwner ? points[0] : points[points.length - 1];
      for (const row of [0, 1, 2]) {
        const candidate: LayoutLabel = {
          text,
          fullText,
          x: Math.round(anchor.x - w / 2),
          y: atOwner
            ? anchor.y + 8 + row * (LABEL_H + 2)
            : anchor.y - 8 - LABEL_H - row * (LABEL_H + 2),
          w,
          h: LABEL_H,
        };
        label = candidate;
        if (!labels.some((other) => rectsOverlap(candidate, other, 2))) break;
      }
      labels.push(label as LayoutLabel);
    }
    return {
      key: `${chain.edge.parent}>${chain.edge.child}`,
      parent: chain.edge.parent,
      child: chain.edge.child,
      points,
      label,
    };
  });

  // ── Actions and consideration ────────────────────────────────────────────
  const pairCount = new Map<string, number>();
  const pairSeen = new Map<string, number>();
  const pairKey = (flow: RawFlow) => [flow.from, flow.to].sort().join("|");
  for (const flow of rawFlows) {
    if (flow.from !== flow.to)
      pairCount.set(pairKey(flow), (pairCount.get(pairKey(flow)) ?? 0) + 1);
  }
  const selfCount = new Map<string, number>();
  const arcLanes = new Map<number, number>();
  const badges: Point[] = [];
  const letter = (index: number) => String.fromCharCode(65 + index);

  const flows: LayoutFlow[] = [];
  rawFlows.forEach((flow) => {
    const source = nodeById.get(flow.from);
    const target = nodeById.get(flow.to);
    if (!source || !target) return;
    const base = {
      key: letter(flows.length),
      type: flow.type,
      kind: flow.kind,
      from: flow.from,
      to: flow.to,
      label: flow.label,
    };
    if (flow.from === flow.to) {
      const used = selfCount.get(flow.from) ?? 0;
      selfCount.set(flow.from, used + 1);
      const badge = {
        x: source.x + source.w - 6 - used * (BADGE_R * 2 + 4),
        y: source.y + 2,
      };
      badges.push(badge);
      flows.push({ ...base, points: null, control: null, badge });
      return;
    }
    const total = pairCount.get(pairKey(flow)) as number;
    const seen = pairSeen.get(pairKey(flow)) ?? 0;
    pairSeen.set(pairKey(flow), seen + 1);
    const lane = seen - (total - 1) / 2;
    const others = nodes.filter(
      (node) => node.id !== flow.from && node.id !== flow.to,
    );
    let points: Point[];
    let control: Point | null = null;

    if (source.y === target.y) {
      const leftToRight = source.x < target.x;
      const between = others.some(
        (node) =>
          node.y === source.y &&
          node.x > Math.min(source.x, target.x) &&
          node.x < Math.max(source.x, target.x),
      );
      if (!between) {
        const y = Math.round(source.y + source.h / 2 + lane * 22);
        points = [
          { x: leftToRight ? source.x + source.w : source.x, y },
          { x: leftToRight ? target.x : target.x + target.w, y },
        ];
      } else {
        // Another entity stands between them: go under the row.
        const row = Math.round((source.y - PANEL_PAD) / (NODE_H + V_GAP));
        const used = arcLanes.get(row) ?? 0;
        arcLanes.set(row, used + 1);
        const y = source.y + source.h + 10 + used * 7;
        const inset = 26 + used * 10;
        const fromX = leftToRight
          ? source.x + source.w - inset
          : source.x + inset;
        const toX = leftToRight
          ? target.x + inset
          : target.x + target.w - inset;
        points = [
          { x: fromX, y: source.y + source.h },
          { x: fromX, y },
          { x: toX, y },
          { x: toX, y: target.y + target.h },
        ];
      }
    } else {
      const from = center(source);
      const to = center(target);
      // Keep clear of an ownership line that runs straight between the two.
      const beside =
        Math.abs(from.x - to.x) < 24 ||
        edges.some(
          (edge) =>
            (edge.parent === flow.from && edge.child === flow.to) ||
            (edge.parent === flow.to && edge.child === flow.from),
        );
      const shift = lane * 20 + (beside && total === 1 ? 34 : 0);
      const start = { x: from.x + shift, y: from.y };
      const end = { x: to.x + shift, y: to.y };
      const a = exitPoint(source, end, start);
      const b = exitPoint(target, start, end);
      points = [a, b];
      const blocked = (p: Point, q: Point) =>
        others.some((node) => segmentHitsRect(p, q, node, 6));
      if (blocked(a, b)) {
        const middle = { x: (start.x + end.x) / 2, y: (start.y + end.y) / 2 };
        const length = Math.hypot(end.x - start.x, end.y - start.y) || 1;
        const normal = {
          x: -(end.y - start.y) / length,
          y: (end.x - start.x) / length,
        };
        // Bow the arrow around the entity in its way. The peak of the curve
        // is half the distance of its control point.
        for (const bulge of [50, -50, 85, -85, 125, -125, 170, -170]) {
          const candidate = {
            x: middle.x + normal.x * bulge * 2,
            y: middle.y + normal.y * bulge * 2,
          };
          const ca = exitPoint(source, candidate, start);
          const cb = exitPoint(target, candidate, end);
          const peak = quadraticPoint(ca, candidate, cb, 0.5);
          let clear = peak.x > BADGE_R + 4 && peak.y > BADGE_R + 4;
          for (let i = 1; clear && i < 16; i += 1) {
            const p = quadraticPoint(ca, candidate, cb, i / 16);
            if (others.some((node) => pointInRect(p, node, 8))) clear = false;
          }
          if (clear) {
            points = [ca, cb];
            control = candidate;
            break;
          }
        }
      }
    }

    let badge = flowPoint({ points, control }, 0.5);
    for (const t of [0.5, 0.36, 0.64, 0.25, 0.75]) {
      const candidate = flowPoint({ points, control }, t);
      badge = candidate;
      const clear =
        !badges.some(
          (other) =>
            Math.hypot(other.x - candidate.x, other.y - candidate.y) <
            BADGE_R * 2 + 2,
        ) && !nodes.some((node) => pointInRect(candidate, node, BADGE_R - 2));
      if (clear) break;
    }
    badge = { x: Math.round(badge.x), y: Math.round(badge.y) };
    badges.push(badge);
    flows.push({ ...base, points, control, badge });
  });

  // An arrow that runs under the last row, or a bowed arrow, may reach past
  // the entities: grow the panel to hold it.
  for (const flow of flows) {
    if (!flow.points) continue;
    if (!flow.control) {
      const lowest = Math.max(...flow.points.map((point) => point.y));
      height = Math.max(height, lowest + BADGE_R + PANEL_PAD / 2);
      continue;
    }
    const peak = quadraticPoint(
      flow.points[0],
      flow.control,
      flow.points[1],
      0.5,
    );
    width = Math.max(width, Math.ceil(peak.x) + BADGE_R + PANEL_PAD / 2);
    height = Math.max(height, Math.ceil(peak.y) + BADGE_R + PANEL_PAD / 2);
  }

  return { key, kind, step, nodes, ownership, flows, width, height };
}

/** One panel per step, then the post-closing structure. */
export function buildChartPanels(chart: TransactionChart): LayoutPanel[] {
  const panels: LayoutPanel[] = [];
  const survivorTerms = new Map<string, string>();
  chart.steps.forEach((step, index) => {
    const { entities, edges } = panelState(chart, index);
    const rawFlows: RawFlow[] = [
      ...chart.actions
        .filter((action) => action.step === step.id)
        .map((action) => ({ type: "action" as const, ...action })),
      ...chart.consideration
        .filter((item) => item.step === step.id)
        .map((item) => ({ type: "consideration" as const, ...item })),
    ];
    const leaving = new Set(
      chart.entities
        .filter((entity) => entity.ceases_in === step.id)
        .map((entity) => entity.id),
    );
    panels.push(
      layoutPanel(
        step.id,
        "step",
        step,
        entities,
        edges,
        rawFlows,
        new Map(survivorTerms),
        leaving,
      ),
    );
    for (const action of chart.actions) {
      if (
        action.step === step.id &&
        action.kind === "merger" &&
        action.survivor_term
      ) {
        survivorTerms.set(action.to, action.survivor_term);
      }
    }
  });
  const post = panelState(chart, chart.steps.length);
  panels.push(
    layoutPanel(
      "post",
      "post",
      null,
      post.entities,
      post.edges,
      [],
      survivorTerms,
      new Set(),
    ),
  );
  return panels;
}
