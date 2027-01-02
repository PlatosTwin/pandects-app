/** Point and rectangle helpers for the transaction structure chart layout. */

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

export function mean(values: number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

// ── Geometry helpers ──────────────────────────────────────────────────────

export function center(rect: Rect): Point {
  return { x: rect.x + rect.w / 2, y: rect.y + rect.h / 2 };
}

export function rectsOverlap(a: Rect, b: Rect, margin = 0): boolean {
  return (
    a.x < b.x + b.w + margin &&
    b.x < a.x + a.w + margin &&
    a.y < b.y + b.h + margin &&
    b.y < a.y + a.h + margin
  );
}

export function pointInRect(point: Point, rect: Rect, margin = 0): boolean {
  return (
    point.x > rect.x - margin &&
    point.x < rect.x + rect.w + margin &&
    point.y > rect.y - margin &&
    point.y < rect.y + rect.h + margin
  );
}

/** Where the ray from the center of `rect` toward `toward` leaves the rect. */
export function exitPoint(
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

export function flowPoint(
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

export function segmentHitsRect(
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
