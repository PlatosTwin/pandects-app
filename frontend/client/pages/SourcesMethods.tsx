import { useEffect, useMemo, useRef, useState } from "react";
import ResizeObserverPolyfill from "resize-observer-polyfill";
import { DocsTableOfContents } from "@/components/DocsTableOfContents";
import { PageShell } from "@/components/PageShell";
import { scheduleWhenBrowserIdle } from "@/lib/idle";
import { GapsSection } from "./sources-methods/GapsSection";
import {
  MlModelsSection,
  type MetricsData,
} from "./sources-methods/MlModelsSection";
import { OverviewSection } from "./sources-methods/OverviewSection";
import { PipelineSection } from "./sources-methods/PipelineSection";
import { ValidationsSection } from "./sources-methods/ValidationsSection";

export default function SourcesMethods() {
  const firstStepRef = useRef<HTMLDivElement | null>(null);
  const lastStepRef = useRef<HTMLDivElement | null>(null);
  const pipelineRef = useRef<HTMLDivElement | null>(null);
  const progressRef = useRef<HTMLDivElement | null>(null);
  const [pipelineLine, setPipelineLine] = useState({ top: 0, height: 0 });
  const pendingHashRef = useRef<string | null>(null);
  const pipelineMetricsRef = useRef<{
    firstCenter: number;
    lastCenter: number;
    lineTop: number;
    lineHeight: number;
  } | null>(null);
  const metricsRef = useRef<HTMLDivElement | null>(null);
  const [shouldLoadMetrics, setShouldLoadMetrics] = useState(false);
  const [metricsData, setMetricsData] = useState<MetricsData | null>(null);

  const navItems = useMemo(
    () => [
      { id: "overview", label: "Overview" },
      { id: "data-pipeline-architecture", label: "Data Pipeline Architecture" },
      { id: "ml-models", label: "ML Models" },
      {
        id: "exhibit-model",
        label: "Exhibit Model",
        indent: true,
      },
      {
        id: "page-classifier-model",
        label: "Page Classifier Model",
        indent: true,
      },
      { id: "tagging-model", label: "Tagging Model", indent: true },
      { id: "gaps-and-callouts", label: "Gaps and Other Call Outs" },
      { id: "validations", label: "Validations" },
    ],
    [],
  );

  const scrollToSection = (id: string, instant = false) => {
    const el = document.getElementById(id);
    if (!el) return;

    const prefersReducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;

    // Calculate target position manually to avoid scrollIntoView inconsistencies
    // with scroll-margin-top during concurrent re-renders
    const rect = el.getBoundingClientRect();
    const scrollMarginTop =
      parseFloat(getComputedStyle(el).scrollMarginTop) || 0;
    const targetY = window.scrollY + rect.top - scrollMarginTop;

    window.scrollTo({
      top: targetY,
      behavior: instant || prefersReducedMotion ? "auto" : "smooth",
    });
  };

  useEffect(() => {
    // A deep link stays "pending" until the reader takes over (wheel, touch,
    // keys) or a few seconds pass; while pending, layout shifts from the lazy
    // metrics re-scroll to the target so the link never lands short.
    let settleTimer = 0;
    const release = () => {
      pendingHashRef.current = null;
      window.clearInterval(settleTimer);
    };
    // Re-check the target while pending; cheap, and independent of
    // ResizeObserver timing in throttled or background tabs.
    const settle = () => {
      const pending = pendingHashRef.current;
      if (!pending) return;
      const el = document.getElementById(pending);
      if (!el) return;
      const margin = parseFloat(getComputedStyle(el).scrollMarginTop) || 0;
      if (Math.abs(el.getBoundingClientRect().top - margin) > 2) {
        scrollToSection(pending, true);
      }
    };
    // The initial deep link jumps; later hash changes (TOC clicks) animate.
    const syncFromHash = (instant = false) => {
      let id: string;
      try {
        id = decodeURIComponent(window.location.hash.replace(/^#/, ""));
      } catch {
        return;
      }
      if (!id || !document.getElementById(id)) return;
      pendingHashRef.current = id;
      window.clearTimeout(releaseTimer);
      window.clearInterval(settleTimer);
      releaseTimer = window.setTimeout(release, 6000);
      // Only the initial jump settles; a smooth TOC scroll must not be cut short.
      if (instant) settleTimer = window.setInterval(settle, 250);
      // Targets below the metrics need them loaded to settle their offsets.
      setShouldLoadMetrics(true);
      scrollToSection(id, instant);
    };
    const onHashChange = () => syncFromHash();

    let releaseTimer = 0;
    const timer = window.setTimeout(() => syncFromHash(true), 0);
    const inputEvents = ["wheel", "touchstart", "keydown", "pointerdown"] as const;

    window.addEventListener("hashchange", onHashChange);
    inputEvents.forEach((name) =>
      window.addEventListener(name, release, { passive: true }),
    );
    return () => {
      window.clearTimeout(timer);
      window.clearTimeout(releaseTimer);
      window.clearInterval(settleTimer);
      window.removeEventListener("hashchange", onHashChange);
      inputEvents.forEach((name) => window.removeEventListener(name, release));
    };
  }, []);

  useEffect(() => {
    const updateProgress = () => {
      const metrics = pipelineMetricsRef.current;
      if (!metrics) return;
      const denom = metrics.lastCenter - metrics.firstCenter;
      if (!denom) return;
      const viewportHeight = window.innerHeight || 1;
      const viewportMid = window.scrollY + viewportHeight / 2;
      const rawProgress = (viewportMid - metrics.firstCenter) / denom;
      const clamped = Math.min(1, Math.max(0, rawProgress));
      if (progressRef.current) {
        // Add will-change during animation
        progressRef.current.style.willChange = "transform";
        progressRef.current.style.transform = `scaleY(${clamped})`;
        // Remove will-change after animation completes
        requestAnimationFrame(() => {
          setTimeout(() => {
            if (progressRef.current) {
              progressRef.current.style.willChange = "auto";
            }
          }, 300);
        });
      }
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
      const firstCenter = firstRect.top + scrollY + firstRect.height / 2;
      const lastCenter = lastRect.top + scrollY + lastRect.height / 2;
      let lineTop = 0;
      let lineHeight = 0;
      if (containerRect) {
        lineTop = firstRect.top - containerRect.top + firstRect.height / 2;
        const bottom = lastRect.top - containerRect.top + lastRect.height / 2;
        lineHeight = Math.max(0, bottom - lineTop);
        setPipelineLine((prev) =>
          Math.abs(prev.top - lineTop) > 0.5 ||
          Math.abs(prev.height - lineHeight) > 0.5
            ? { top: lineTop, height: lineHeight }
            : prev,
        );
      }
      pipelineMetricsRef.current = {
        firstCenter,
        lastCenter,
        lineTop,
        lineHeight,
      };
      // Don't call updateProgress directly inside updateMetrics to avoid potential layout thrashing
      // Instead, just ensure the next scroll/frame picks up the new metrics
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
    if (observer) {
      if (pipelineRef.current) observer.observe(pipelineRef.current);
      if (firstStepRef.current) observer.observe(firstStepRef.current);
      if (lastStepRef.current) observer.observe(lastStepRef.current);
    }
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", scheduleMetrics);
      if (observer) observer.disconnect();
      if (raf) window.cancelAnimationFrame(raf);
      if (metricsRaf) window.cancelAnimationFrame(metricsRaf);
    };
  }, []);

  useEffect(() => {
    if (shouldLoadMetrics) return;
    if (typeof window === "undefined") return;
    const target = metricsRef.current;
    if (!target) return;

    if (!("IntersectionObserver" in window)) {
      setShouldLoadMetrics(true);
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setShouldLoadMetrics(true);
          observer.disconnect();
        }
      },
      { rootMargin: "400px" },
    );

    observer.observe(target);
    return () => observer.disconnect();
  }, [shouldLoadMetrics]);

  useEffect(() => {
    if (!shouldLoadMetrics) return;
    let cancelled = false;

    const load = () => {
      void import("./sources-methods/sources-methods-metrics").then((mod) => {
        if (cancelled) return;
        setMetricsData({
          classifier: mod.classifierEvalData,
          ner: mod.nerEvalData,
          exhibit: mod.exhibitEvalData,
        });
      });
    };

    const cancelLoad = scheduleWhenBrowserIdle(load, 1800, 800);

    return () => {
      cancelled = true;
      cancelLoad();
    };
  }, [shouldLoadMetrics]);

  // Cleanup will-change on unmount
  useEffect(() => {
    return () => {
      if (progressRef.current) {
        progressRef.current.style.willChange = "auto";
      }
    };
  }, []);

  return (
    <PageShell
      layout="docs"
      title="Sources & Methods"
      toc={
        <DocsTableOfContents
          items={navItems.map(({ id, label, indent }) => ({
            id,
            label,
            level: indent ? 1 : 0,
          }))}
        />
      }
    >
        <article className="space-y-12 min-w-0">
          <OverviewSection />

          <PipelineSection
            pipelineRef={pipelineRef}
            progressRef={progressRef}
            firstStepRef={firstStepRef}
            lastStepRef={lastStepRef}
            pipelineLine={pipelineLine}
          />

          <MlModelsSection metricsRef={metricsRef} metricsData={metricsData} />

          <GapsSection />

          <ValidationsSection />
        </article>
    </PageShell>
  );
}
