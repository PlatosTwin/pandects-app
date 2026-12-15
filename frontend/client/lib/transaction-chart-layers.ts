/** Layer assignment and in-layer ordering for the transaction structure chart layout. */

export interface PanelEdge {
  parent: string;
  child: string;
  label: string | null;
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

export interface Alignment {
  from: string;
  to: string;
  /** How many more rows the panel may get to make this pair level. */
  maxExtraRows: number;
}

export function assignLayers(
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

export interface Slot {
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
export function placeInOrder(desired: number[], separation: number[]): number[] {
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
