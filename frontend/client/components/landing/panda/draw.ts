import { clamp, mix, smooth, type Route } from "./route";

const tr = (x: number, y: number, r = 0) => `translate(${x} ${y}) rotate(${r})`;
const scale = (x: number, y = x) => ` scale(${x} ${y})`;
const ramp = (x: number, a: number, b: number) => smooth((x - a) / (b - a));
const pulse = (x: number, a: number, b: number, c: number) => ramp(x, a, b) * (1 - ramp(x, b, c));
const sin = Math.sin,
  pi = Math.PI;

// One stride. The shoulder rolls down over the forefoot before the
// back paws gather under the belly. All lengths are in drawing units.
// time  height  pitch  hip  shoulder  neck   nod   hind paw  forepaw  arch
// prettier-ignore
const poses = [
    [0,     42,     8,   -23,    12,    -5,    1,   -22,17,    12,10,    2],
    [.07,   37,     7,   -21,    10,    -3,    5,   -15,11,    11,10,    3],
    [.13,   36,     1,   -20,    10,    -1,    7,   -13,10,    10,11,    4],
    [.21,   39,    -7,   -21,    12,    -4,    3,   -12,10,    14,16,    3],
    [.32,   42,   -11,   -23,    13,    -7,   -2,   -27,11,    23,20,    1],
    [.45,   43,    -7,   -26,    15,    -8,   -3,   -45,16,    36,18,    0],
    [.56,   43,    -1,   -27,    15,    -6,    0,   -52,20,    42,14,    0],
    [.68,   44,     5,   -27,    15,    -4,    3,   -47,22,    41,12,    0],
    [.81,   45,     9,   -26,    14,    -4,    3,   -37,23,    31,10,    0],
    [.92,   44,    10,   -24,    13,    -5,    1,   -29,21,    18,10,    1],
    [1,     42,     8,   -23,    12,    -5,    1,   -22,17,    12,10,    2]
  ];
function pose(v: number) {
  v = (v + 1) % 1;
  const k = poses.findIndex((r) => r[0] > v) - 1;
  const a = poses[k],
    b = poses[k + 1],
    c = poses[k + 2] || poses[1],
    d = poses[k - 1] || poses[poses.length - 2];
  const h = b[0] - a[0],
    f = (v - a[0]) / h;
  const prev = a[0] - d[0] + (k === 0 ? 1 : 0),
    next = c[0] - b[0] + (k === poses.length - 2 ? 1 : 0);
  return a.map((_, j) => {
    const l = (a[j] - d[j]) / prev,
      m = (b[j] - a[j]) / h,
      r = (c[j] - b[j]) / next;
    const inSlope = l * m <= 0 ? 0 : (2 * l * m) / (l + m),
      outSlope = m * r <= 0 ? 0 : (2 * m * r) / (m + r);
    return mix(a[j], b[j], smooth(f)) + h * f * (1 - f) * ((1 - f) * inSlope - f * outSlope);
  });
}

export function pandaAnimator(root: SVGSVGElement) {
  const svg = Object.fromEntries(
    Array.from(root.querySelectorAll<SVGElement>("[data-part]"), (el) => [el.dataset.part!, el]),
  );
  const move = (id: string, transform: string) => svg[id].setAttribute("transform", transform);
  const alpha = (id: string, value: number) => svg[id].setAttribute("opacity", String(value));
  const curve = (id: string, ...args: unknown[]) => svg[id].setAttribute("d", args.flat(Infinity).join(" "));
  const paw = (x: number, y: number, w: number, curl = 0) => [
    "C", x + w + 2, y - 3 + curl, x + w + 2, y + 5 + curl, x + 5, y + 6.2 + curl,
    "C", x - 1, y + 7.8, x - w, y + 7.5 - curl, x - w, y - 1 - curl,
  ];
  return function draw(t: number, routePlan: Route, size: number) {
    const { path, runUp, high, middle, entry, route, finale, sample } = routePlan;
    const { x, y, spin, phase, p, q, age, flight, u } = sample(t);
    const launch = t - finale,
      summit = t - high.touch,
      first = t - entry.lift;
    const airborne = flight >= 0,
      flip = launch >= 0,
      quick = p.plant < 0.1;
    const ground = quick
      ? 0.21 * u
      : p.brake != null
        ? 0.12 * ramp(u, 0, 0.51) + 0.09 * ramp(u, 0.54, 1)
        : p === middle
          ? 0.113 * ramp(age, 0, 0.088) + 0.097 * ramp(flight, -0.093, 0)
          : 0.104 * ramp(age, 0, 0.081) + 0.106 * ramp(flight, -0.076, 0);
    const gait = flip ? 0.21 + 0.19 * ramp(launch, 0, 0.15) : airborne ? 0.21 + 0.79 * phase : ground;
    const arc = flip ? 0 : sin(pi * phase);
    const shorter = q ? arc * clamp(1 - (q.x - p.x) / 57) : 0;
    const settle = quick || p.brake != null ? 0 : ramp(age, 0.033, 0.106) * (1 - ramp(flight, -0.11, -0.027));
    // Forepaws catch the drop first. The haunches tuck underneath a
    // beat later, then drive the long bound across the low bars.
    const [start, stepUp, push, catchBar, skim] = path;
    const chest =
      pulse(t - start.touch, -0.043, 0.036, 0.103) + 1.35 * pulse(t - catchBar.touch, -0.056, 0.035, 0.118);
    const hips = pulse(t - start.touch, 0.018, 0.08, 0.151) + pulse(t - catchBar.touch, 0.008, 0.082, 0.158);
    // The front paws are already reaching forward as the back feet push.
    const release = p.brake == null ? 0 : ramp(flight, -0.42 * p.plant, 0.024) * (1 - ramp(phase, 0, 0.34));
    const gather = pulse(t - push.lift, -0.151, -0.06, 0.052);
    const stretch = p === push ? pulse(phase, 0, 0.41, 0.89) : 0;
    const reachDown = pulse(t - catchBar.touch, -0.226, -0.064, 0.046);
    const rise = p === stepUp ? pulse(phase, 0, 0.37, 0.89) : p === catchBar ? 0.53 * arc : 0;
    const low = p === skim ? arc : 0;
    const gaze =
      ramp(t, runUp.touch - 0.065, runUp.touch + 0.13) * (1 - ramp(summit, -0.38, -0.16)) +
      ramp(first, -0.245, -0.03) * (1 - ramp(first, 0.04, 0.28));
    const spring = t - runUp.lift;
    const climb = pulse(first, -0.028, 0.115, 0.367) + pulse(spring, -0.03, 0.155, runUp.up + 0.022);
    const rearUp = ramp(spring, -0.064, 0.063) * (1 - ramp(spring, 0.112, runUp.up - 0.012));
    const drive = pulse(spring, -0.018, 0.099, runUp.up - 0.025);
    const drop = (t - high.lift) / high.air;
    const dive = ramp(drop, -0.14, 0.26) * (1 - ramp(drop, 0.57, 1));
    const descent = p === middle ? clamp((q.y - p.y) / 65) * pulse(phase, 0.35, 0.78, 1) : 0;
    const down = 0.8 * dive + descent;
    const load = pulse(first, -0.09, -0.038, 0.04) + pulse(spring, -0.126, -0.073, 0.012);
    const away = ramp(launch, 0, 0.156);
    const tuck =
      ramp(launch, 0.069, 0.284) *
      (1 - 0.34 * pulse(launch, 0.41, 0.59, 0.801)) *
      (1 - ramp(launch, 0.91, 1.142));
    const open = away - tuck;
    const [, lift, tilt, hip, shoulder, neck, nod, rearX, rearH, foreX, foreH, arch] = pose(gait);
    const farH = pose(gait - 0.103),
      farF = pose(gait + 0.093);
    const before = sample(Math.max(0, t - 0.025)),
      after = sample(t + 0.025);
    const soften = 4 * Math.tanh((before.y + after.y - 2 * y) / (16 * size)) * (1 - away);
    const height =
      lift -
      soften +
      3.4 * settle -
      2.2 * load +
      3.2 * rearUp -
      5 * dive -
      1.9 * chest -
      1.8 * hips -
      2.6 * gather +
      2.7 * reachDown -
      1.5 * low;
    const pitch =
      tilt -
      13 * climb -
      38 * rearUp -
      3 * gaze +
      38 * dive +
      21 * descent -
      3.5 * settle +
      8 * away +
      3.8 * chest -
      3 * hips -
      5 * gather -
      9 * rise +
      8 * reachDown -
      3 * stretch -
      0.48 * tilt * low;
    const hx = hip + 2.5 * shorter + 6 * tuck + 2.1 * gather - 2.7 * stretch;
    const sx = shoulder - 1.5 * shorter - 3 * tuck + 2.4 * stretch - 1.5 * chest;
    const mid = (hx + sx) * 0.5;
    const pivotX = (mid + 1.4) * away,
      pivotY = 2.2 * away + 2.6 * tuck;
    move("flight", tr(x, y - height * size, spin + pitch) + scale(size) + tr(-pivotX, -pivotY));

    // Invert the rocking motion at ground contact to keep each planted
    // foot fixed. In flight the limbs travel with the body.
    const step = airborne
      ? (mix(-p.reach, q ? q.reach : 0, flip ? away : smooth(phase)) *
          (p.brake != null ? 1 - 0.68 * arc : 1)) /
        size
      : (p.x - x) / size;
    const carry = flip
      ? away
      : Math.max(pulse(phase, 0, 0.47, 1), ramp(spring, 0, 0.068) * (1 - ramp(spring, 0.162, runUp.up)));
    const rad = (-pitch * (1 - carry) * pi) / 180,
      c = Math.cos(rad),
      s = sin(rad);
    const foot = (px: number, h: number, tx: number, ty: number) => {
      const u = px + step,
        v = height - h;
      return [mix(u * c - v * s, tx, tuck), mix(u * s + v * c, ty, tuck)];
    };
    const [bx, by] = foot(
      rearX + 13 * shorter - 5 * open - 9 * drive - 4 * stretch + 3 * hips,
      rearH + 5 * open + 6 * drive + 3 * chest + 3 * stretch,
      -13,
      28,
    );
    const [fx, fy] = foot(
      foreX - 15 * shorter + 9 * open + 11 * drive + 6 * stretch + 5 * reachDown + 13 * release,
      foreH + 2 * climb + 2 * open + 4 * drive + 5 * rise + 3 * hips + 2 * release,
      11,
      27,
    );
    const [brx, bry] = foot(
      farH[7] + 7 + 14 * shorter - 12 * open + 4 * arc - 7 * stretch,
      farH[8] + 3 * arc + 4 * open + 3 * reachDown,
      -6,
      26,
    );
    const [frx, fry] = foot(
      farF[9] + 5 - 14 * shorter + 16 * open + 4 * arc + 6 * rise + 9 * release,
      farF[10] + 3 * arc + 2 * climb + 3 * stretch + 2 * hips,
      19,
      25,
    );
    const kick = pulse(gait, 0.27, 0.55, 0.835) * (1 - away);
    const rx = hx - 24 + 2 * tuck,
      ry = 1 + 4 * tuck;
    const top = -28 - 0.74 * arch - 2.4 * tuck;
    const bottom = 23 + 1.5 * arc + 2.2 * tuck + 1.2 * settle;
    const mx = mid - 2.8,
      ax = sx - 16 - 1.5 * arc,
      tip = sx + 20;
    curve(
      "off-hind",
      "M", hx - 4, -6,
      "Q", hx + 18, -11, hx + 18, 5,
      "Q", hx + 19, 15, brx + 9, bry - 5,
      paw(brx, bry, 10, 1.5 * kick),
      "Q", brx - 11, bry - 13, hx - 4, -6,
      "Z",
    );
    curve(
      "off-front",
      "M", sx, -8,
      "Q", sx + 23, -14, sx + 23, 4,
      "Q", sx + 23, 12, frx + 9, fry - 6,
      paw(frx, fry, 10),
      "Q", frx - 14, fry - 8, sx, -8,
      "Z",
    );
    curve("tail", "M", rx + 5, ry - 5, "C", rx - 5, ry - 6, rx - 9, ry + 6, rx + 6, ry + 7, "Z");

    // A single rim around overlapping masses keeps the broad shoulders
    // and haunches continuous through both reach and compression.
    const back = ["M", rx, ry, "C", rx - 1, -20, mx - 22, top, mx, top];
    const belly = [
      "C", tip + 1, 15, mx + 20, bottom, mx, bottom,
      "C", mx - 19, bottom, rx + 1, 18, rx, ry,
      "Z",
    ];
    const barrel = [back, "C", mx + 22, top, tip, -19, tip, 0, belly];
    const knee = mix(hx + 12, bx + 11, 0.55);
    const rear = [
      "M", rx, ry,
      "C", rx + 7, -5, knee - 6, -4, knee, 10,
      "C", knee + 2, 16, bx + 8 + 3 * kick, by - 10 + 3 * kick, bx + 9, by - 5 + 2 * kick,
      paw(bx, by, 11.7, 2.5 * kick),
      "C", bx - 13, by - 10, rx, 16, rx, ry,
      "Z",
    ];
    const front = [
      "M", mx, top,
      "C", mx + 22, top, tip, -19, tip, 0,
      "C", tip, 13, fx + 6, fy - 10, fx + 9.8, fy - 5,
      paw(fx, fy, 11.7, -1.3 * kick),
      "C", fx - 13, fy - 9, ax - 2, 24, ax - 1, 9,
      "Q", ax - 5, -10, mx, top,
      "Z",
    ];
    curve("rim", barrel, rear, front);
    curve("coat", barrel, rear, front);
    const underside = [
      "C", sx + 6, 17, mx + 13, bottom, mx, bottom,
      "C", mx - 18, bottom, rx + 13, 11, rx, ry,
    ];
    curve("mantle", back, "C", mx + 8, top, sx + 9, -15, sx + 9, 1, underside, "Z");
    curve(
      "belly",
      "M", sx + 9, 1, underside,
      "C", rx + 13, 7, mx - 15, bottom - 4, mx, bottom - 4,
      "Q", sx + 3, bottom - 5, sx + 9, 1,
      "Z",
    );
    curve("limbs", rear, front);
    curve("chest", "M", sx - 4, -11, "Q", sx, 14, sx + 14, 13, "Q", sx + 19, 12, sx + 18, 3, "Z");
    curve(
      "toes",
      "M", fx + 6, fy + 4 - 1.2 * kick,
      "l", -0.7, -2.3,
      "M", fx + 2, fy + 4.8 - kick,
      "l", -0.8, -2.4,
      "M", bx + 5, by + 4 + 2 * kick,
      "l", -0.5, -2.3,
      "M", bx + 1, by + 4.8 + kick,
      "l", -0.6, -2.2,
    );
    curve("fold", "M", rx + 8, 4, "q", 5, -2, 10, 1, "M", ax + 2, -7, "q", -2, 8, 0, 14);

    // The muzzle follows the direction of travel. The jaw stays nestled
    // in the shoulder as the forehead comes down after each paw strike.
    const hit = route.reduce((peak, bar) => Math.max(peak, pulse(t - bar.touch, -0.017, 0.045, 0.126)), 0);
    const peek = pulse(summit, -0.8, -0.605, -0.388) + pulse(first, -0.17, -0.045, 0.14);
    const lookDown = pulse(summit, -0.046, 0.114, 0.384);
    const side = clamp(35 / 47 - 0.14 * peek - 0.055 * settle - 0.48 * tuck + 0.052 * arc);
    const turn =
      2 -
      0.48 * tilt +
      0.48 * nod +
      3.6 * hit -
      9 * gaze -
      9 * peek +
      4.6 * climb +
      7 * rearUp +
      6.4 * lookDown +
      13 * tuck +
      2 * away;
    const angle = (turn * pi) / 180,
      cos = Math.cos(angle),
      sn = sin(angle);
    const baseX = sx + 4 + 1.2 * arc - 1.6 * hit;
    const baseY = neck * 0.6 - 2.1 * gaze - 1.1 * settle + 1.5 * down + 1.4 * tuck - 1;
    const headX = baseX + (16 - 2 * tuck) * cos,
      headY = baseY + (16 - 2 * tuck) * sn;
    const skull = (u: number, v: number): [number, number] => [headX + cos * u - sn * v, headY + sn * u + cos * v];
    const seamX = mx + 13.5,
      seamY = top + 1.2;
    const noseX = 13.1 + 9.4 * side,
      noseY = 9.1 - 3.35 * side;
    const cheek = 21.6 - 3.6 * side,
      jawX = 4 + 6 * side,
      chin = 20 - 1.6 * side;
    curve(
      "nape",
      "M", seamX, seamY,
      "C", seamX + 9, seamY - 0.7, skull(-12, -20), skull(-2, -20),
      "C", skull(9, -20), skull(cheek - 4, -15), skull(cheek, -5),
      "C", skull(cheek + 1, -1), skull(22 + 3.6 * side, 2), skull(22 + 3.6 * side, 7.7),
      "C", skull(22 + 3.6 * side, 14), skull(19 + side, chin), skull(jawX, chin),
      "C", skull(-8, chin), skull(-16, 15), skull(-20, 7),
      "Q", seamX + 7, -12, seamX, seamY,
      "Z",
    );
    move("head", tr(headX, headY, turn));
    const highEar = skull(13.4 - 12.5 * side, -18.1 - 2.4 * side);
    move("ear", tr(...highEar, turn) + scale(0.98 - 0.18 * side, 0.99 - 0.09 * side));
    move("nearEar", tr(-14.6 + 4 * side, -18.9 + 2.6 * side, 9 - 19 * side + 3 * hit) + scale(1, 1.08));
    curve(
      "jaw",
      "M", -17, 7,
      "C", -10, chin - 2, 3, chin - 1, jawX + 6, chin - 2,
      "C", jawX - 2, chin + 0.3, -9, chin, -17, 7,
      "Z",
    );
    const blink = Math.max(
      pulse(first, -0.091, -0.043, 0.009),
      pulse(summit, -0.009, 0.039, 0.097),
      tuck * 0.97,
    );
    const sight = 1.15 * lookDown + 1.1 * down - 1.9 * gaze + (0.55 * tilt) / 10;
    const xMask = -1.1 + 7.8 * side,
      yMask = 1.55 - 1.95 * side;
    move("mask", tr(xMask, yMask, 10 - 13 * side) + scale(1.035, 1));
    move("eyes", tr(1.25 + 1.14 * side, -0.75 + sight * 0.37) + scale(1, 1 - 0.91 * blink));
    move("farPatch", tr(17.45 + 2 * side, 0.2, -14) + scale(0.86 - 0.66 * side, 0.93 - 0.22 * side));
    alpha("farPatch", 1 - ramp(side, 0.21, 0.48));
    move("farEye", scale(1, 1 - 0.91 * blink));
    move("muzzle", tr(noseX, noseY, -6 + 13 * side));
    curve("muzzleShade", "M", -11, 4, "Q", -9, -2, -4, -2.4, "Q", -7, 0, -6, 3, "Q", -10, 2, -11, 4, "Z");
    curve(
      "mouth",
      "M", 0.1, 2.6,
      "Q", -0.4, 7.6, -6.2, 5.4,
      "M", -0.9, 5.1,
      "Q", 0.4, 6.2, 2.8 - 2.3 * side, 5 - 0.5 * side,
    );
    const support = q && phase > 0.5 ? q : p;
    const floor = support.index < 0;
    const distance = Math.hypot(floor ? 0 : (x - support.x) * 1.25, y - support.y);
    move(
      "contactShade",
      tr(floor ? x : support.x, support.y + 0.4) + scale((floor ? 1.85 : 1) - 0.43 * clamp(distance / 24), 1),
    );
    alpha("contactShade", (floor ? 0.25 : 0.54) * (1 - ramp(distance, 0, 22)));
  };
}
