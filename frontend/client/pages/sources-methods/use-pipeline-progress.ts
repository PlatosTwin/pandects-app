import { useEffect, useRef, useState } from "react";
import ResizeObserverPolyfill from "resize-observer-polyfill";

/**
 * The pipeline's connecting line (from the first step's center to the last
 * step's) and its fill, which follows the middle of the viewport.
 */
export function usePipelineProgress() {
  const firstStepRef = useRef<HTMLDivElement | null>(null);
  const lastStepRef = useRef<HTMLDivElement | null>(null);
  const pipelineRef = useRef<HTMLDivElement | null>(null);
  const progressRef = useRef<HTMLDivElement | null>(null);
  const [pipelineLine, setPipelineLine] = useState({ top: 0, height: 0 });

  useEffect(() => {
    const progress = progressRef.current;
    let metrics: { firstCenter: number; lastCenter: number } | null = null;
    let willChangeTimer = 0;

    const updateProgress = () => {
      if (!metrics || !progress) return;
      const denom = metrics.lastCenter - metrics.firstCenter;
      if (!denom) return;
      const viewportHeight = window.innerHeight || 1;
      const viewportMid = window.scrollY + viewportHeight / 2;
      const rawProgress = (viewportMid - metrics.firstCenter) / denom;
      const clamped = Math.min(1, Math.max(0, rawProgress));
      // will-change only while the fill moves; one timer, restarted per frame.
      progress.style.willChange = "transform";
      progress.style.transform = `scaleY(${clamped})`;
      window.clearTimeout(willChangeTimer);
      willChangeTimer = window.setTimeout(() => {
        progress.style.willChange = "auto";
      }, 300);
    };

    let raf = 0;
    const onScroll = () => {
      if (raf) return;
      raf = window.requestAnimationFrame(() => {
        raf = 0;
        updateProgress();
      });
    };

    const updateMetrics = () => {
      const firstEl = firstStepRef.current;
      const lastEl = lastStepRef.current;
      if (!firstEl || !lastEl) return;
      const firstRect = firstEl.getBoundingClientRect();
      const lastRect = lastEl.getBoundingClientRect();
      if (!firstRect.height || !lastRect.height) return;
      const containerRect = pipelineRef.current?.getBoundingClientRect();
      const scrollY = window.scrollY;
      if (containerRect) {
        const lineTop = firstRect.top - containerRect.top + firstRect.height / 2;
        const bottom = lastRect.top - containerRect.top + lastRect.height / 2;
        const lineHeight = Math.max(0, bottom - lineTop);
        setPipelineLine((prev) =>
          Math.abs(prev.top - lineTop) > 0.5 ||
          Math.abs(prev.height - lineHeight) > 0.5
            ? { top: lineTop, height: lineHeight }
            : prev,
        );
      }
      // The next scroll frame picks these up; updating the fill here too
      // would read and write layout in the same pass.
      metrics = {
        firstCenter: firstRect.top + scrollY + firstRect.height / 2,
        lastCenter: lastRect.top + scrollY + lastRect.height / 2,
      };
    };

    let metricsRaf = 0;
    const scheduleMetrics = () => {
      if (metricsRaf) return;
      metricsRaf = window.requestAnimationFrame(() => {
        metricsRaf = 0;
        updateMetrics();
      });
    };

    updateMetrics();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", scheduleMetrics);
    const Observer =
      typeof ResizeObserver !== "undefined"
        ? ResizeObserver
        : ResizeObserverPolyfill;
    const observer = new Observer(scheduleMetrics);
    if (pipelineRef.current) observer.observe(pipelineRef.current);
    if (firstStepRef.current) observer.observe(firstStepRef.current);
    if (lastStepRef.current) observer.observe(lastStepRef.current);
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", scheduleMetrics);
      observer.disconnect();
      if (raf) window.cancelAnimationFrame(raf);
      if (metricsRaf) window.cancelAnimationFrame(metricsRaf);
      window.clearTimeout(willChangeTimer);
      if (progress) progress.style.willChange = "auto";
    };
  }, []);

  return { firstStepRef, lastStepRef, pipelineRef, progressRef, pipelineLine };
}
