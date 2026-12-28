type Gust = { arrival: number; speed: number; strength: number };

// The brush runs from (0, 0) to (100, 0). Measure the nearest point along
// that blade in screen pixels, including any movement from earlier clicks.
function distanceToBlade(x: number, y: number, { a, b, e, f }: DOMMatrix) {
  const along = ((x - e) * a + (y - f) * b) / (a * a + b * b);
  const t = Math.max(0, Math.min(100, along));
  return Math.hypot(x - e - a * t, y - f - b * t);
}

export function listenForWind(svg: SVGSVGElement) {
  const leaves = Array.from(svg.querySelectorAll<SVGGElement>("[data-pivot]"), (node) => ({
    node,
    pivot: node.dataset.pivot!.split(" ").map(Number),
    rest: node.getAttribute("transform")!,
    gusts: [] as Gust[],
  }));
  let frame: number | undefined;
  let stretch = 1;

  function sway(now: number) {
    frame = undefined;
    for (const leaf of leaves) {
      if (!leaf.gusts.length) continue;
      leaf.gusts = leaf.gusts.filter(({ arrival }) => now - arrival < 2100);
      if (!leaf.gusts.length) {
        leaf.node.setAttribute("transform", leaf.rest);
        continue;
      }
      let bend = 0;
      let curl = 0;
      for (const { arrival, speed, strength } of leaf.gusts) {
        const age = Math.max(0, now - arrival) / 1000;
        const phase = age * speed;
        const force = strength * (1 - Math.exp(-20 * age)) * Math.exp(-2.6 * age);
        bend += force * Math.sin(phase);
        curl += force * Math.sin(phase * 1.7) * Math.sin(phase);
      }
      // Undo the narrow gutter's horizontal compression during rotation.
      // Limit the arc to keep the tips in the margin even on repeated clicks.
      const angle = 32 * Math.tanh(bend) / Math.max(1, stretch);
      const width = 1 - 0.34 * Math.tanh(curl);
      const [x, y] = leaf.pivot;
      leaf.node.setAttribute("transform",
        `scale(${stretch} 1) rotate(${angle} ${x / stretch} ${y}) scale(${1 / stretch} 1) ${leaf.rest} scale(1 ${width})`);
      frame ??= requestAnimationFrame(sway);
    }
  }

  function blow(event: MouseEvent) {
    const hover = event.type === "pointermove";
    if (event.defaultPrevented || (!hover && (!event.detail || event.button !== 0))) return;
    const { clientX: x, clientY: y } = event;
    const box = svg.getBoundingClientRect();
    const margin = hover ? 16 : 55;
    if (!box.width || !box.height || x < box.left - margin || x > box.right + margin ||
        y < box.top - margin || y > box.bottom + margin) return;
    if (window.getSelection()?.isCollapsed === false) return;
    const controls = "a,button,input,textarea,select,label,summary,[contenteditable],[role=button],[role=link]";
    if (event.target instanceof Element && event.target.closest(controls)) return;

    const blades = [];
    for (const leaf of leaves) {
      const matrix = leaf.node.getScreenCTM();
      if (!matrix) continue;
      blades.push({ leaf, matrix, distance: distanceToBlade(x, y, matrix) });
    }
    // The bare stalk leans from 9% of the frame at its base to 29% at the top.
    const stalkX = box.left + box.width * (0.29 - 0.20 * (y - box.top) / box.height);
    if (Math.abs(x - stalkX) > margin && blades.every(({ distance }) => distance > margin)) return;

    const now = performance.now();
    stretch = (box.height / 610) / (box.width / 240);
    const wind = hover && event.movementX ? Math.sign(event.movementX) : x < stalkX ? 1 : -1;
    for (const { leaf, matrix, distance } of blades) {
      const { a, b } = matrix;
      // The gust pushes across the stalk and lifts even horizontal leaves.
      const direction = Math.sign(-wind * b - 0.4 * a) || 1;
      const proximity = 1 / (1 + distance / (hover ? 55 : 95));
      leaf.gusts.push({
        arrival: now + distance * 0.8,
        speed: (hover ? 7 : 4.3) + 4.9 * proximity + 0.8 * (1 - Math.hypot(a, b)),
        strength: direction * proximity * (hover ? 0.19 : 1),
      });
    }
    frame ??= requestAnimationFrame(sway);
    return true;
  }

  // A sweep through the leaves should feel like a light brush, even on
  // a high polling rate mouse. A resting pointer adds no more energy.
  let lastBrush: { x: number; y: number } | undefined;
  let nextBrush = 0;
  function rustle(event: PointerEvent) {
    if (event.pointerType !== "mouse" || event.buttons) return;
    const { clientX: x, clientY: y } = event;
    if (lastBrush && Math.hypot(x - lastBrush.x, y - lastBrush.y) < 22) return;
    lastBrush = undefined;
    const now = performance.now();
    if (now < nextBrush) return;
    const hit = blow(event);
    // Sample misses at most once per 16 ms, so fast mice don't force
    // repeated layout reads between frames.
    nextBrush = now + (hit ? 150 : 16);
    if (hit) lastBrush = { x, y };
  }

  window.addEventListener("click", blow, { passive: true });
  window.addEventListener("pointermove", rustle, { passive: true });
  return () => {
    window.removeEventListener("click", blow);
    window.removeEventListener("pointermove", rustle);
    if (frame !== undefined) cancelAnimationFrame(frame);
    for (const { node, rest } of leaves) node.setAttribute("transform", rest);
  };
}
