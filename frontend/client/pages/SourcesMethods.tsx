import { useCallback, useEffect, useRef, useState } from "react";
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
import { useDeepLinkSettle } from "./sources-methods/use-deep-link-settle";
import { usePipelineProgress } from "./sources-methods/use-pipeline-progress";

const NAV_ITEMS = [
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
];

export default function SourcesMethods() {
  const metricsRef = useRef<HTMLDivElement | null>(null);
  // Without IntersectionObserver (old browsers, tests) the metrics load at once.
  const [shouldLoadMetrics, setShouldLoadMetrics] = useState(
    () => typeof window !== "undefined" && !("IntersectionObserver" in window),
  );
  const [metricsData, setMetricsData] = useState<MetricsData | null>(null);

  // Targets below the metrics need them loaded to settle their offsets.
  const loadMetrics = useCallback(() => setShouldLoadMetrics(true), []);
  useDeepLinkSettle(loadMetrics);
  const { firstStepRef, lastStepRef, pipelineRef, progressRef, pipelineLine } =
    usePipelineProgress();

  useEffect(() => {
    if (shouldLoadMetrics) return;
    const target = metricsRef.current;
    if (!target) return;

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

  return (
    <PageShell
      layout="docs"
      title="Sources & Methods"
      toc={
        <DocsTableOfContents
          items={NAV_ITEMS.map(({ id, label, indent }) => ({
            id,
            label,
            level: indent ? 1 : 0,
          }))}
        />
      }
    >
      <article className="min-w-0 space-y-12 leading-relaxed wrap-anywhere">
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
