import { useEffect, useRef } from "react";
import { pandaAnimator } from "./draw";
import { plan, type Route } from "./route";

/** Farthest the tumbling panda reaches above its sampled footing, with room to spare. */
const REACH = 64;

function play(svg: SVGSVGElement, onFinish: () => void) {
  const chart = svg.parentElement?.querySelector(".filing-bars");
  const band = svg.closest(".landing-inventory");
  if (!chart || !band || !window.IntersectionObserver || !window.ResizeObserver) return;
  const drawing = svg.querySelector("g")!;
  const draw = pandaAnimator(svg);
  let route: Route | null = null;
  let frame = 0;
  let elapsed = 0;
  let previous: number | null = null;
  let previousTop: number | undefined;
  let closed = false;
  let visible = false;
  // Scrolling past the chart must not cut a fall short.
  let falling = false;
  let size = 0;

  const tick = (now: number) => {
    if (closed) return;
    const bounds = band.getBoundingClientRect();
    if (!route) {
      const bars = Array.from(chart.querySelectorAll(":scope > span"), (bar) => {
        const { left, width, top } = bar.getBoundingClientRect();
        return { x: left + width / 2, y: top - bounds.top };
      });
      // On a short screen, leave the first bounds visible at the bottom edge.
      route = plan({
        bars,
        floor: bounds.height,
        entryFloor: Math.min(bounds.height, window.innerHeight - bounds.top),
        center: bounds.left + bounds.width / 2,
      });
      size = 0.428 * Math.min(1, chart.clientWidth / 485);
    }
    if (previous !== null) elapsed += Math.min(70, now - previous) / 1000;
    // The page goes on below the band, so fall until the window's edge hides the panda.
    const fallen = route && elapsed >= route.end && route.sample(elapsed).y + bounds.top > window.innerHeight + REACH;
    if (!route || size === 0 || fallen) {
      stop();
      onFinish();
      return;
    }
    if (bounds.top !== previousTop) {
      drawing.setAttribute("transform", `translate(0 ${bounds.top})`);
      previousTop = bounds.top;
    }
    falling = elapsed >= route.finale;
    draw(elapsed, route, size);
    if (previous === null) svg.classList.remove("hidden");
    previous = now;
    frame = requestAnimationFrame(tick);
  };

  function schedule() {
    cancelAnimationFrame(frame);
    previous = null;
    if ((visible || falling) && !document.hidden && !closed) frame = requestAnimationFrame(tick);
    else svg.classList.add("hidden");
  }
  const visibility = new IntersectionObserver(
    ([entry]) => {
      visible = entry.intersectionRatio >= 0.75;
      schedule();
    },
    { threshold: 0.75 },
  );
  visibility.observe(chart);
  document.addEventListener("visibilitychange", schedule);

  // Re-measure after a resize or a refresh of the live chart data.
  const resize = new ResizeObserver(() => {
    route = null;
  });
  resize.observe(band);
  resize.observe(chart);
  const changes = new MutationObserver(() => {
    route = null;
  });
  changes.observe(chart, { childList: true, attributes: true, attributeFilter: ["style"], subtree: true });

  function stop() {
    closed = true;
    cancelAnimationFrame(frame);
    visibility.disconnect();
    resize.disconnect();
    changes.disconnect();
    document.removeEventListener("visibilitychange", schedule);
  }
  return stop;
}

export function Panda({ onFinish }: { onFinish: () => void }) {
  const svg = useRef<SVGSVGElement>(null);
  useEffect(() => {
    if (svg.current) return play(svg.current, onFinish);
  }, [onFinish]);
  return (
    <svg
      aria-hidden="true"
      ref={svg}
      fill="none"
      className="pointer-events-none fixed inset-0 z-10 hidden h-full w-full overflow-hidden print:hidden"
    >
      <g>
        <g stroke="#1e2b33" strokeLinejoin="round" strokeLinecap="round" strokeWidth="3.7">
          <ellipse data-part="contactShade" fill="#031a37" stroke="none" rx="7" ry="1.2" />
          <g data-part="flight">
            <path data-part="off-hind" fill="#24323a" />
            <path data-part="off-front" fill="#27363d" />
            <path data-part="tail" fill="#eee4ce" />
            <path data-part="rim" strokeWidth="6.1" />
            <path data-part="coat" fill="#303e46" stroke="none" />
            <path data-part="mantle" fill="#fff9eb" stroke="none" />
            <path data-part="belly" fill="#ebddc8" stroke="none" />
            <path data-part="limbs" fill="#303e46" stroke="none" />
            <path data-part="chest" fill="#24323b" stroke="none" />
            <path data-part="toes" strokeWidth="1.7" />
            <path data-part="fold" stroke="#526066" strokeWidth="1.35" />
            <g data-part="ear" strokeWidth="2.7">
              <path d="M-6 1 C-9 -7 3 -10 6 -4 C9 2 4 7 -2 6Z" fill="#334149" />
              <path d="M-4 0 Q-3 -6 2 -4 Q6 -2 3 3 Z" fill="#1b2830" stroke="none" />
            </g>
            <path data-part="nape" fill="#fff9ec" strokeWidth="2.9" />
            <g data-part="head" stroke="none">
              <path data-part="jaw" fill="#eee1c9" />
              <g data-part="nearEar" stroke="#1e2b33" strokeWidth="2.8">
                <path d="M-4.5 6 C-10 4 -9 -5 -3 -7 C3 -9 9 -4 7 2 Q5 7 -4.5 6Z" fill="#38474e" />
                <path d="M-4 3 C-6 -2 -3 -5 1 -4 Q6 -3 4 2 Q1 1 -4 3Z" fill="#1c2931" stroke="none" />
              </g>
              <g data-part="farPatch">
                <path d="M-4 -6 C-1 -10 4 -5 5 2 C6 9 1 10 -2 6 Q-7 -1 -4 -6" fill="#35434b" />
                <ellipse data-part="farEye" cx="1.1" cy="0" rx="1.95" ry="2.2" fill="#152027" />
              </g>
              <g data-part="mask">
                <path
                  d="M-7.3 3.2 C-6 -.8 -.7 -7.7 3 -7.3 C7.6 -7.1 8.3 -3 6.6 1 C5.2 4.8 -.5 9.6 -5.1 8.2 Q-8.9 7 -7.3 3.2Z"
                  fill="#33414a"
                />
                <g data-part="eyes">
                  <ellipse fill="#122028" stroke="#536064" strokeWidth=".5" rx="2.15" ry="2.4" />
                  <circle cx=".7" cy="-.88" r=".63" fill="#fff9ed" opacity=".87" />
                </g>
              </g>
              <g data-part="muzzle">
                <path data-part="muzzleShade" fill="#f2e6d2" />
                <path data-part="mouth" fill="none" stroke="#27333a" strokeWidth="1.45" />
                <path
                  d="M-4.1 -.8 C-4.4 -3.4 3.2 -3.4 3.7 -1.4 Q4.2 1.5 .6 3.4 Q-2.4 3.8 -4.1 -.8Z"
                  fill="#1b2830"
                />
              </g>
            </g>
          </g>
        </g>
      </g>
    </svg>
  );
}
