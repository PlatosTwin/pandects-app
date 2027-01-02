type Point = { x: number; y: number };
type Footfall = Point & {
  index: number;
  plant: number;
  height: number;
  reach: number;
  brake?: number;
  touch: number;
  lift: number;
  apex: number;
  up: number;
  air: number;
  lead: number;
};

export type Track = {
  bars: Point[];
  floor: number;
  entryFloor?: number;
  center: number;
};

export const clamp = (x: number) => Math.max(0, Math.min(1, x));
export const mix = (a: number, b: number, u: number) => a + (b - a) * u;
export const smooth = (x: number) => {
  const u = clamp(x);
  return u * u * (3 - 2 * u);
};

// Each stop specifies the time on the ground, clearance above the higher
// bar, and how far the torso rolls over the paws before the next push.
function stop(
  point: Point,
  index: number,
  plant: number,
  height: number,
  reach = 3.15,
  brake?: number,
): Footfall {
  return { ...point, index, plant, height, reach, brake, touch: 0, lift: 0, apex: 0, up: 0, air: 0, lead: 1 };
}

function entrance(first: Point, floor: number) {
  // Adapt the run-in to the left margin. Keep the last bound near the chart.
  const start = -27;
  const end = Math.max(20, first.x - 60);
  const count = Math.min(6, Math.round((end - start) / 46));
  const approach = [stop({ x: start, y: floor }, -1, 0.005, 9)];
  for (let i = 1; i < count; i++) {
    const x = mix(start, end, i / count);
    const high = (count - i) % 2 === 1;
    approach.push(stop({ x, y: floor }, -1, high ? 0.048 : 0.054, high ? 19 : 11.5));
  }
  approach.push(stop({ x: end, y: floor }, -1, 0.076, 17));
  return approach;
}

export function plan({ bars, floor, entryFloor = floor, center }: Track) {
  const last = bars.length - 1;
  // Reserve two landings after the peak, even in a new record year.
  const peak = bars.slice(0, -2).reduce((best, bar, i) => (bar.y < bars[best].y ? i : best), 0);
  if (peak < 8) return null;
  const stride = (fraction: number, plant: number, height: number, reach: number, brake?: number) => {
    const index = Math.round(peak * fraction);
    return stop(bars[index], index, plant, height, reach, brake);
  };
  const approach = entrance(bars[0], entryFloor);
  const entry = approach.at(-1)!;
  const runUp = stride(0.86, 0.298, 17, 0);
  const high = stride(1, 0.146, 1.2, 0);
  const midpoint = Math.ceil((peak + last) / 2);
  const middle = stop(bars[midpoint], midpoint, 0.19, 17);
  const finish = stop(bars[last], last, 0.061, 0);
  const path = [
    stride(0, 0.124, 21, 4.8, 0.49),
    stride(0.19, 0.078, 14, 5.1, 0.2),
    stride(0.33, 0.166, 31, 5.4, 0.79),
    stride(0.57, 0.142, 16, 5.9, 0.75),
    stride(0.76, 0.084, 9, 4.6, 0.33),
    runUp,
    high,
    middle,
    finish,
  ];
  const route = [...approach, ...path];
  let clock = 0;
  for (const [index, p] of route.entries()) {
    p.touch = clock;
    clock += p.plant;
    p.lift = clock;
    const q = route[index + 1];
    if (!q) break;
    const between = p.index < 0 ? [] : bars.slice(p.index + 1, q.index);
    const obstacle = Math.min(p.y, q.y, ...between.map((b) => b.y));
    const stepDown = p === middle && q.y > obstacle + 26;
    p.apex = Math.min(p.y - p.height, q.y - p.height, obstacle - (stepDown ? 25 : Math.min(p.height, 8)));
    p.lead = stepDown ? 1.88 : 1;
    const g = p === runUp || p === entry ? 1870 : p === high ? 1200 : 2180;
    p.up = Math.sqrt((2 * (p.y - p.apex)) / g);
    p.air = p.up + Math.sqrt((2 * (q.y - p.apex)) / g);
    clock += p.air;
  }

  function sample(t: number) {
    const index = route.findIndex((_, i) => !route[i + 1] || t < route[i + 1].touch);
    const p = route[index],
      q = route[index + 1];
    const age = t - p.touch,
      flight = t - p.lift;
    const u = clamp(age / p.plant);
    const v = 2 * u - 1;
    const transfer = mix(v, v ** 3, p.brake ?? (p === middle ? 1 : 0));
    let x = p.x + transfer * p.reach,
      y = p.y,
      spin = 0,
      phase = 0;
    if (flight >= 0 && q) {
      phase = clamp(flight / p.air);
      const dx =
        p === runUp
          ? phase * (0.76 + 0.24 * phase)
          : p === high
            ? phase ** 1.41 + 0.8 * phase ** 4 * (1 - phase)
            : 1 - (1 - phase) ** p.lead;
      x = mix(p.x + p.reach, q.x - q.reach, dx);
      y = p.apex + (p.y - p.apex) * ((flight - p.up) / p.up) ** 2;
    } else if (flight >= 0) {
      phase = clamp(flight / 1.08);
      x = mix(p.x + p.reach, center, 1 - (1 - phase) ** 4.15);
      y = p.y - 173 * flight + (floor + 103 - p.y + 173 * 1.155) * (flight / 1.155) ** 2;
      // Build angular velocity once, then carry it through both revolutions.
      const elapsed = flight < 0.15 ? (flight * flight) / 0.3 : flight - 0.075;
      spin = 682 * elapsed - 11 * Math.sin(4 * Math.PI * elapsed);
    }
    return { x, y, spin, phase, p, q, age, flight, u };
  }

  return { entry, path, runUp, high, middle, sample, route, finale: finish.lift, end: finish.lift + 1.155 };
}

export type Route = NonNullable<ReturnType<typeof plan>>;
