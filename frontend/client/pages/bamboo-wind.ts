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
    rest: node.getAttribute("transform")!,
    gusts: [] as Gust[],
  }));
  let frame: number | undefined;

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
      // Turn around the stem, then roll the blade along its own axis.
      // Soft limits keep a flurry of clicks from folding it over.
      const angle = 32 * Math.tanh(bend);
      const width = 1 - 0.34 * Math.tanh(curl);
      leaf.node.setAttribute("transform",
        `rotate(${angle} ${leaf.node.dataset.pivot}) ${leaf.rest} scale(1 ${width})`);
      frame ??= requestAnimationFrame(sway);
    }
  }

  function blow(event: MouseEvent) {
    if (!event.detail || event.button !== 0 || event.defaultPrevented) return;
    if (event.target instanceof Element && event.target.closest("a,button,input,textarea,select,[role=button]")) return;
    const { clientX: x, clientY: y } = event;
    const box = svg.getBoundingClientRect();
    const margin = 55;
    if (!box.width || !box.height || x < box.left - margin || x > box.right + margin ||
        y < box.top - margin || y > box.bottom + margin) return;

    const blades = leaves.map((leaf) => {
      const matrix = leaf.node.getScreenCTM()!;
      return { leaf, matrix, distance: distanceToBlade(x, y, matrix) };
    });
    // A click on the bare stalk can still send a gentle gust to the crown.
    const stalkX = box.left + box.width * (0.29 - 0.20 * (y - box.top) / box.height);
    if (Math.abs(x - stalkX) > margin && blades.every(({ distance }) => distance > margin)) return;

    const now = performance.now();
    const wind = x < stalkX ? 1 : -1;
    for (const { leaf, matrix, distance } of blades) {
      const { a, b } = matrix;
      // The gust pushes across the stalk and lifts even horizontal leaves.
      const direction = Math.sign(-wind * b - 0.4 * a) || 1;
      const proximity = 1 / (1 + distance / 95);
      leaf.gusts.push({
        arrival: now + distance * 0.8,
        speed: 4.3 + 4.9 * proximity + 0.8 * (1 - Math.hypot(a, b)),
        strength: direction * proximity,
      });
    }
    frame ??= requestAnimationFrame(sway);
  }

  window.addEventListener("click", blow, { passive: true });
  return () => {
    window.removeEventListener("click", blow);
    if (frame !== undefined) cancelAnimationFrame(frame);
    for (const { node, rest } of leaves) node.setAttribute("transform", rest);
  };
}
