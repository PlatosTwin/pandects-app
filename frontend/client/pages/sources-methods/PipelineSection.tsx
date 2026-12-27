import type { RefObject } from "react";
import { cn } from "@/lib/utils";
import { Badge, badgeVariants } from "@/components/ui/badge";
import { GITHUB_URL } from "@/components/navigation-links";
import { Eyebrow } from "@/components/ui/eyebrow";
import { ExternalLink } from "@/components/ui/external-link";
import { HelpTooltip } from "@/components/ui/help-tooltip";
import { TOOLTIP_PANEL_CLASS } from "./tooltip-panel";

// The light warning token is 4.4:1 on its own 10% tint; a slightly darker
// shade clears WCAG AA (4.5:1) for this small mono text.
const markupHighlightClass =
  "rounded-sm bg-warning/10 px-1 text-[hsl(30_90%_30%)] dark:text-warning";

export function PipelineSection({
  pipelineRef,
  progressRef,
  firstStepRef,
  lastStepRef,
  pipelineLine,
}: {
  pipelineRef: RefObject<HTMLDivElement | null>;
  progressRef: RefObject<HTMLDivElement | null>;
  firstStepRef: RefObject<HTMLDivElement | null>;
  lastStepRef: RefObject<HTMLDivElement | null>;
  pipelineLine: { top: number; height: number };
}) {
  return (
    <section
      id="data-pipeline-architecture"
      className="scroll-mt-32 space-y-4"
      aria-labelledby="data-pipeline-architecture-heading"
    >
      <h2
        id="data-pipeline-architecture-heading"
        className="text-xl font-semibold tracking-tight text-foreground"
      >
        Pipeline Architecture
      </h2>
      <p className="prose-copy">
        Our pipeline takes raw EDGAR filings and produces clean XML,
        structured sections, and taxonomy labels. We use three ML models
        plus targeted LLM calls where they are the better tool. We use{" "}
        <ExternalLink
          href="https://dagster.io/"
          className="text-primary underline underline-offset-2 hover:underline"
        >
          Dagster
        </ExternalLink>{" "}
        to orchestrate the pipeline, which is defined in full on{" "}
        <ExternalLink
          href={`${GITHUB_URL}/tree/main/etl/`}
          className="text-primary underline underline-offset-2 hover:underline"
        >
          GitHub
        </ExternalLink>
        .
      </p>
      <div ref={pipelineRef} className="relative">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute left-4 -translate-x-1/2 w-[2px]"
          style={{ top: pipelineLine.top, height: pipelineLine.height }}
        >
          <div className="absolute left-0 top-0 h-full w-full bg-[linear-gradient(to_bottom,hsl(var(--border)/0.6)_0,hsl(var(--border)/0.6)_6px,transparent_6px,transparent_12px)] bg-size-[2px_12px] bg-repeat-y" />
          <div
            ref={progressRef}
            className="absolute left-0 top-0 h-full w-full origin-top bg-linear-to-b from-success/40 via-success/80 to-success shadow-[0_0_10px_hsl(var(--success)/0.35)]"
            style={{ transform: "scaleY(0)" }}
          />
        </div>
        <ol className="space-y-8" aria-label="Pipeline steps">
          <li className="relative flex gap-4">
            <div
              ref={firstStepRef}
              className="relative z-10 flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-border bg-background text-xs font-semibold text-muted-foreground before:absolute before:left-full before:top-1/2 before:h-px before:w-3 before:-translate-y-1/2 before:bg-border/70"
            >
              1
            </div>
            <div className="space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm font-semibold text-foreground">
                  Ingestion
                </span>
                <a
                  href="#exhibit-model"
                  className={cn(
                    badgeVariants({ variant: "chip" }),
                    "hover:border-primary/40",
                  )}
                >
                  Exhibit Model
                </a>
              </div>
              <p className="text-sm prose-copy">
                Identifies new definitive agreements and stages links to
                the raw content on EDGAR for processing.
              </p>
            </div>
          </li>
          <li className="relative flex gap-4">
            <div className="relative z-10 flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-border bg-background text-xs font-semibold text-muted-foreground before:absolute before:left-full before:top-1/2 before:h-px before:w-3 before:-translate-y-1/2 before:bg-border/70">
              2
            </div>
            <div className="space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm font-semibold text-foreground">
                  Normalization
                </span>
                <HelpTooltip
                  label="Why we split and classify pages"
                  content={
                    <>
                      Why split agreements into pages? Because our NER
                      model has a limited context window, meaning we'd
                      have to chunk agreement text regardless, and page
                      markers are built-in split points. Why categorize
                      pages into classes? Primarily to identify body
                      pages, which form the core of agreements, and to
                      increase the accuracy of our Tagging Model, which
                      likely would struggle with the structural variety of
                      appendices and exhibit sections.
                    </>
                  }
                  tooltipProps={{
                    side: "top",
                    className: TOOLTIP_PANEL_CLASS,
                  }}
                  delayDuration={300}
                  popoverProps={{
                    side: "top",
                    className: TOOLTIP_PANEL_CLASS,
                  }}
                />
                <a
                  href="#page-classifier-model"
                  className={cn(
                    badgeVariants({ variant: "chip" }),
                    "hover:border-primary/40",
                  )}
                >
                  Page Classifier Model
                </a>
              </div>
              <p className="text-sm prose-copy">
                Splits agreements into pages, sanitizes HTML, and
                classifies each as{" "}
                <span className="font-mono text-xs text-foreground">
                  front_matter
                </span>
                ,{" "}
                <span className="font-mono text-xs text-foreground">
                  toc
                </span>
                ,{" "}
                <span className="font-mono text-xs text-foreground">
                  body
                </span>
                ,{" "}
                <span className="font-mono text-xs text-foreground">
                  sig
                </span>
                , or{" "}
                <span className="font-mono text-xs text-foreground">
                  back_matter
                </span>
                .
              </p>
              <div className="rounded-xl border border-border bg-muted/30 p-4">
                <div className="grid gap-4 md:grid-cols-2">
                  <div>
                    <Eyebrow className="flex items-center gap-2">
                      Before
                      <Badge
                        variant="chip"
                        className="font-mono font-normal text-[10px] text-muted-foreground"
                      >
                        HTML
                      </Badge>
                    </Eyebrow>
                    <p className="mt-2 text-xs font-mono text-muted-foreground">
                      <span className={markupHighlightClass}>
                        &lt;p style="margin:0pt;text-align:center;..."&gt;
                      </span>
                      <span className={markupHighlightClass}>
                        &lt;font style="..."&gt;
                      </span>
                      ARTICLE&nbsp;2
                      <span className={markupHighlightClass}>
                        &lt;/font&gt;&lt;/p&gt;
                      </span>
                      <span className={markupHighlightClass}>
                        &lt;p style="..."&gt;&lt;font style="..."&gt;
                      </span>
                      THE ARRANGEMENT
                      <span className={markupHighlightClass}>
                        &lt;/font&gt;&lt;/p&gt;
                      </span>
                      <span className={markupHighlightClass}>
                        &lt;p
                        style="...text-indent:-72pt;..."&gt;&lt;font&gt;
                      </span>
                      Section&nbsp;2.1
                      <span className={markupHighlightClass}>
                        &lt;font&gt;&lt;/font&gt;
                      </span>
                      Arrangement
                      <span className={markupHighlightClass}>
                        &lt;/font&gt;&lt;/p&gt;
                      </span>
                      <span className={markupHighlightClass}>
                        &lt;p
                        style="...text-indent:36pt;..."&gt;&lt;font&gt;
                      </span>
                      The Company, the Parent and the Purchaser agree that
                      the Arrangement will be implemented…
                      <span className={markupHighlightClass}>
                        &lt;/font&gt;&lt;/p&gt;
                      </span>
                    </p>
                  </div>
                  <div>
                    <Eyebrow className="flex items-center gap-2">
                      After
                      <Badge
                        variant="chip"
                        className="font-mono font-normal text-[10px] text-muted-foreground"
                      >
                        Plain Text
                      </Badge>
                    </Eyebrow>
                    <p className="mt-2 text-sm text-foreground">
                      ARTICLE 2<br />
                      <br />
                      THE ARRANGEMENT
                      <br />
                      <br />
                      Section 2.1 Arrangement
                      <br />
                      <br />
                      The Company, the Parent and the Purchaser agree that
                      the Arrangement will be implemented…
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </li>
          <li className="relative flex gap-4">
            <div className="relative z-10 flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-border bg-background text-xs font-semibold text-muted-foreground before:absolute before:left-full before:top-1/2 before:h-px before:w-3 before:-translate-y-1/2 before:bg-border/70">
              3
            </div>
            <div className="space-y-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm font-semibold text-foreground">
                  Tagging
                </span>
                <a
                  href="#tagging-model"
                  className={cn(
                    badgeVariants({ variant: "chip" }),
                    "hover:border-primary/40",
                  )}
                >
                  Tagging Model
                </a>
              </div>
              <p className="text-sm prose-copy">
                Applies the tagging model to{" "}
                <span className="font-mono text-xs text-foreground">
                  body
                </span>{" "}
                pages, marking articles, sections, and page numbers.
              </p>
              <div className="rounded-xl border border-border bg-muted/30 p-4">
                <div className="grid gap-4 md:grid-cols-2">
                  <div>
                    <Eyebrow className="flex items-center gap-2">
                      Before
                      <Badge
                        variant="chip"
                        className="font-mono font-normal text-[10px] text-muted-foreground"
                      >
                        Plain Text
                      </Badge>
                    </Eyebrow>
                    <p className="mt-2 text-sm prose-copy">
                      ARTICLE 2<br />
                      <br />
                      THE ARRANGEMENT
                      <br />
                      <br />
                      Section 2.1 Arrangement
                      <br />
                      <br />
                      The Company, the Parent and the Purchaser agree that
                      the Arrangement will be implemented…
                    </p>
                  </div>
                  <div>
                    <Eyebrow className="flex items-center gap-2">
                      After
                      <Badge
                        variant="chip"
                        className="font-mono font-normal text-[10px] text-muted-foreground"
                      >
                        Tagged Text
                      </Badge>
                    </Eyebrow>
                    <p className="mt-2 text-xs font-mono text-foreground">
                      <span className={markupHighlightClass}>
                        &lt;article&gt;
                      </span>
                      ARTICLE 2<br />
                      <br />
                      THE ARRANGEMENT
                      <span className={markupHighlightClass}>
                        &lt;/article&gt;
                      </span>
                      <br />
                      <br />
                      <span className={markupHighlightClass}>
                        &lt;section&gt;
                      </span>
                      Section 2.1 Arrangement
                      <span className={markupHighlightClass}>
                        &lt;/section&gt;
                      </span>
                      <br />
                      <br />
                      The Company, the Parent and the Purchaser agree that
                      the Arrangement will be implemented…
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </li>
          <li className="relative flex gap-4">
            <div className="relative z-10 flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-border bg-background text-xs font-semibold text-muted-foreground before:absolute before:left-full before:top-1/2 before:h-px before:w-3 before:-translate-y-1/2 before:bg-border/70">
              4
            </div>
            <div className="space-y-3">
              <div className="font-mono text-sm font-semibold text-foreground">
                XML Generation
              </div>
              <p className="text-sm prose-copy">
                Converts tagged body pages into agreement XML, applying a
                small set of rule-checked repairs for common tagging slips
                (such as a stray number tagged as a heading or the same
                heading tagged twice), and upserts section records into
                the sections table.
              </p>
            </div>
          </li>
          <li className="relative flex gap-4">
            <div className="relative z-10 flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-border bg-background text-xs font-semibold text-muted-foreground before:absolute before:left-full before:top-1/2 before:h-px before:w-3 before:-translate-y-1/2 before:bg-border/70">
              5
            </div>
            <div className="space-y-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm font-semibold text-foreground">
                  XML Repair Loop
                </span>
                <Badge variant="chip">LLM</Badge>
              </div>
              <p className="text-sm prose-copy">
                When XML validation fails, we send the affected pages to
                an LLM for repair, reconcile the fixes back into the
                tagged text, regenerate XML, and repeat until the
                agreement either validates or is exhausted by the repair
                pass budget.
              </p>
            </div>
          </li>
          <li className="relative flex gap-4">
            <div className="relative z-10 flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-border bg-background text-xs font-semibold text-muted-foreground before:absolute before:left-full before:top-1/2 before:h-px before:w-3 before:-translate-y-1/2 before:bg-border/70">
              6
            </div>
            <div className="space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm font-semibold text-foreground">
                  Taxonomy
                </span>
                <Badge variant="chip">LLM</Badge>
              </div>
              <p className="text-sm prose-copy">
                An LLM reads the text of each section and assigns
                section-level taxonomy labels for cross-agreement analysis.
                The labels cover part of the agreements.
              </p>
            </div>
          </li>
          <li className="relative flex gap-4">
            <div
              ref={lastStepRef}
              className="relative z-10 flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-border bg-background text-xs font-semibold text-muted-foreground before:absolute before:left-full before:top-1/2 before:h-px before:w-3 before:-translate-y-1/2 before:bg-border/70"
            >
              7
            </div>
            <div className="space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm font-semibold text-foreground">
                  Metadata
                </span>
                <Badge variant="chip">LLM</Badge>
              </div>
              <p className="text-sm prose-copy">
                Adds transaction metadata, including total consideration,
                consideration types, and target and acquirer industries.
              </p>
            </div>
          </li>
        </ol>
      </div>
    </section>
  );
}
