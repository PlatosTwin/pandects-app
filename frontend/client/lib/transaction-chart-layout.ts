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
import {
  type ActionKind,
  type ChartEntity,
  type ChartStep,
  type ConsiderationKind,
  type EntityRole,
  type TransactionChart,
} from "@shared/transaction-chart";
import {
  BOX_TEXT,
  LABEL_MAX_LINES,
  LABEL_MAX_TEXT_W,
  LABEL_PAD_X,
  LABEL_PAD_Y,
  NODE_H,
  NODE_W,
  boxHeight,
  boxTextLines,
  textWidth,
  wrapAtPhrase,
  type BoxTextLines,
} from "./transaction-chart-text";
import {
  center,
  exitPoint,
  flowPoint,
  mean,
  pointInRect,
  quadraticPoint,
  rectsOverlap,
  segmentHitsRect,
  type Point,
  type Rect,
} from "./transaction-chart-geometry";
import {
  assignLayers,
  placeInOrder,
  type Alignment,
  type PanelEdge,
  type Slot,
} from "./transaction-chart-layers";

export {
  BOX_PAD_X,
  BOX_TEXT,
  CAPTION_DOT_W,
  entityCaption,
  entityTypeLine,
  type BoxTextLines,
} from "./transaction-chart-text";
export { quadraticPoint, type Point, type Rect } from "./transaction-chart-geometry";

export const H_GAP = 60;
export const V_GAP = 76;
export const PANEL_PAD = 24;
export const BADGE_R = 10;
const DUMMY_W = 20;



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
  /**
   * The agreement's later term for this entity, from an earlier merger
   * (`survivor_term`) or conversion (`becomes.term`).
   */
  survivorTerm: string | null;
  /** Lines each text of the box takes; the box is tall enough for them. */
  textLines: BoxTextLines;
}

export interface LayoutLabel extends Rect {
  /** The text as drawn, one line or two; the last may end with an ellipsis. */
  lines: string[];
  /** The drawn text on one line. */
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
  nodeH: number,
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

  const layerTop = (layer: number) => PANEL_PAD + layer * (nodeH + V_GAP);
  const nodes: LayoutNode[] = entities.map((entity) => {
    const slot = slots.get(entity.id) as Slot;
    return {
      id: entity.id,
      entity,
      side: entitySide(entity.role),
      x: slot.cx - NODE_W / 2,
      y: layerTop(slot.layer),
      w: NODE_W,
      h: nodeH,
      leaving: leaving.has(entity.id),
      survivorTerm: survivorTerms.get(entity.id) ?? null,
      textLines: boxTextLines(entity, survivorTerms.get(entity.id) ?? null),
    };
  });
  const nodeById = new Map(nodes.map((node) => [node.id, node]));
  let width =
    Math.max(...[...slots.values()].map((slot) => slot.cx + slot.w / 2)) +
    PANEL_PAD;
  let height = layerTop(layerCount - 1) + nodeH + PANEL_PAD;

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
        ? layerTop(upper.layer) + nodeH / 2
        : layerTop(upper.layer) + nodeH;
      const toY = lower.dummy
        ? layerTop(lower.layer) + nodeH / 2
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
        const gapTop = layerTop(segment.gap) + nodeH;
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
      const { lines } = wrapAtPhrase(
        fullText,
        LABEL_MAX_TEXT_W,
        BOX_TEXT.pill,
        LABEL_MAX_LINES,
      );
      const text = lines.join(" ");
      const w = Math.ceil(
        Math.max(...lines.map((line) => textWidth(line, BOX_TEXT.pill))) +
          2 * LABEL_PAD_X +
          2,
      );
      const h = Math.ceil(
        lines.length * BOX_TEXT.pill.line + 2 * LABEL_PAD_Y + 2,
      );
      // The label sits at the end of the line with fewer neighbors: under the
      // owner when the child has several owners, else above the child.
      const owner = slots.get(chain.edge.parent) as Slot;
      const owned = slots.get(chain.edge.child) as Slot;
      const atOwner = owned.up.length > 1 && owner.down.length === 1;
      // Try the middle of the line first, then beside it, one row at a time,
      // at the preferred end of the line and then at the other end. Take the
      // first spot clear of other labels and of every entity; if none is
      // clear, the spot that overlaps least.
      const shifts = [0, w / 2 + 4, -(w / 2 + 4)];
      const ends: Array<{ point: Point; below: boolean }> = [
        {
          point: atOwner ? points[0] : points[points.length - 1],
          below: atOwner,
        },
        {
          point: atOwner ? points[points.length - 1] : points[0],
          below: !atOwner,
        },
      ];
      let fallback: { label: LayoutLabel; cost: number } | null = null;
      search: for (const end of ends) {
        for (const row of [0, 1, 2]) {
          for (const shift of shifts) {
            const candidate: LayoutLabel = {
              lines,
              text,
              fullText,
              x: Math.round(end.point.x - w / 2 + shift),
              y: end.below
                ? end.point.y + 8 + row * (h + 2)
                : end.point.y - 8 - h - row * (h + 2),
              w,
              h,
            };
            const hits = [...labels, ...nodes].filter((other) =>
              rectsOverlap(candidate, other, 2),
            ).length;
            const cost = hits + (candidate.x < 0 || candidate.y < 0 ? 10 : 0);
            if (cost === 0) {
              label = candidate;
              break search;
            }
            if (!fallback || cost < fallback.cost)
              fallback = { label: candidate, cost };
          }
        }
      }
      label ??= fallback?.label ?? null;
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
        const row = Math.round((source.y - PANEL_PAD) / (nodeH + V_GAP));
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
  // Each step shows the structure as it begins. A merger gives its survivor a
  // new term, and a conversion may give the entity a new name, term, type or
  // jurisdiction, for every later panel.
  const survivorTerms = new Map<string, string>();
  const changes = new Map<string, Partial<ChartEntity>>();
  const asOfNow = (entities: ChartEntity[]) =>
    entities.map((entity) => {
      const change = changes.get(entity.id);
      return change ? { ...entity, ...change } : entity;
    });
  const states: Array<{
    entities: ChartEntity[];
    edges: PanelEdge[];
    terms: Map<string, string>;
  }> = [];
  chart.steps.forEach((step, index) => {
    const { entities, edges } = panelState(chart, index);
    states.push({
      entities: asOfNow(entities),
      edges,
      terms: new Map(survivorTerms),
    });
    for (const action of chart.actions) {
      if (action.step !== step.id) continue;
      if (action.kind === "merger" && action.survivor_term)
        survivorTerms.set(action.to, action.survivor_term);
      const becomes = action.kind === "conversion" ? action.becomes : null;
      if (!becomes) continue;
      const change = { ...changes.get(action.to) };
      if (becomes.name) change.name = becomes.name;
      if (becomes.entity_type) change.entity_type = becomes.entity_type;
      if (becomes.jurisdiction) change.jurisdiction = becomes.jurisdiction;
      changes.set(action.to, change);
      if (becomes.term) survivorTerms.set(action.to, becomes.term);
    }
  });
  const post = panelState(chart, chart.steps.length);
  states.push({
    entities: asOfNow(post.entities),
    edges: post.edges,
    terms: survivorTerms,
  });

  // One box height for the whole chart, so the panels read as one drawing.
  const nodeH = Math.max(
    NODE_H,
    ...states.flatMap((state) =>
      state.entities.map((entity) =>
        boxHeight(boxTextLines(entity, state.terms.get(entity.id) ?? null)),
      ),
    ),
  );

  return states.map((state, index) => {
    const step = chart.steps[index] ?? null;
    if (!step) {
      return layoutPanel(
        "post",
        "post",
        null,
        state.entities,
        state.edges,
        [],
        state.terms,
        new Set(),
        nodeH,
      );
    }
    const rawFlows: RawFlow[] = [
      ...chart.actions
        .filter((action) => action.step === step.id)
        .map((action) => ({
          type: "action" as const,
          kind: action.kind,
          from: action.from,
          to: action.to,
          label: action.label,
        })),
      ...chart.consideration
        .filter((item) => item.step === step.id)
        .map((item) => ({
          type: "consideration" as const,
          kind: item.kind,
          from: item.from,
          to: item.to,
          label: item.label,
        })),
    ];
    const leaving = new Set(
      chart.entities
        .filter((entity) => entity.ceases_in === step.id)
        .map((entity) => entity.id),
    );
    return layoutPanel(
      step.id,
      "step",
      step,
      state.entities,
      state.edges,
      rawFlows,
      state.terms,
      leaving,
      nodeH,
    );
  });
}
