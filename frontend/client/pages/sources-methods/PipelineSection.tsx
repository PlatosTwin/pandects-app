import { SectionHeader } from "@/components/SectionHeader";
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

const stepMarker =
  "relative z-10 flex size-8 shrink-0 items-center justify-center rounded-full border border-border bg-background text-sm font-medium text-primary";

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
      <SectionHeader id="data-pipeline-architecture-heading" title="Pipeline Architecture" />
      <p className="prose-copy">
        We use{" "}
        <ExternalLink
          href="https://dagster.io/"
          className="text-primary underline underline-offset-2 hover:underline"
        >
          Dagster
        </ExternalLink>{" "}
        to stage new filings. Processing steps and reviews turn the exhibits
        into searchable sections, XML, and deal records. The{" "}
        <ExternalLink
          href={`${GITHUB_URL}/blob/main/etl/AGENT_RUNBOOK.md`}
          className="text-primary underline underline-offset-2 hover:underline"
        >
          ingestion guide
        </ExternalLink>{" "}
        describes the current workflow.
      </p>
      <div ref={pipelineRef} className="relative">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute left-4 -translate-x-1/2 w-[2px]"
          style={{ top: pipelineLine.top, height: pipelineLine.height }}
        >
          <div className="absolute left-0 top-0 h-full w-full bg-border" />
          <div
            ref={progressRef}
            className="absolute left-0 top-0 h-full w-full origin-top bg-primary"
            style={{ transform: "scaleY(0)" }}
          />
        </div>
        <ol className="space-y-8" aria-label="Pipeline steps">
          <li className="relative flex gap-3 sm:gap-4">
            <div
              ref={firstStepRef}
              className={stepMarker}
            >
              1
            </div>
            <div className="min-w-0 space-y-2 wrap-anywhere">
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
                We score candidate exhibits and record their EDGAR links.
                We check eligibility and possible duplicates before
                processing the text.
              </p>
            </div>
          </li>
          <li className="relative flex gap-3 sm:gap-4">
            <div className={stepMarker}>
              2
            </div>
            <div className="min-w-0 space-y-2 wrap-anywhere">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm font-semibold text-foreground">
                  Normalization
                </span>
                <HelpTooltip
                  label="Why we split and classify pages"
                  content={
                    <>
                      Page breaks give us natural boundaries for the tagging
                      model. Page labels help keep headings in the table of
                      contents or an attached form out of the body text.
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
                We split the exhibit into pages, remove HTML markup, and
                classify each page as{" "}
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
              <div className="rounded-lg bg-muted p-4">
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
          <li className="relative flex gap-3 sm:gap-4">
            <div className={stepMarker}>
              3
            </div>
            <div className="min-w-0 space-y-3 wrap-anywhere">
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
                We apply the tagging model to{" "}
                <span className="font-mono text-xs text-foreground">
                  body
                </span>{" "}
                pages, marking articles, sections, and page numbers.
              </p>
              <div className="rounded-lg bg-muted p-4">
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
          <li className="relative flex gap-3 sm:gap-4">
            <div className={stepMarker}>
              4
            </div>
            <div className="min-w-0 space-y-3 wrap-anywhere">
              <div className="font-mono text-sm font-semibold text-foreground">
                XML Generation
              </div>
              <p className="text-sm prose-copy">
                We build the agreement XML from the tagged body and keep
                other material, such as signatures and appendices, in
                separate elements. We check the document structure before
                extracting sections.
              </p>
            </div>
          </li>
          <li className="relative flex gap-3 sm:gap-4">
            <div className={stepMarker}>
              5
            </div>
            <div className="min-w-0 space-y-3 wrap-anywhere">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm font-semibold text-foreground">
                  Review and Section Extraction
                </span>
              </div>
              <p className="text-sm prose-copy">
                Failed checks trigger a review. We extract sections from
                the body of the latest verified XML and build the search
                and reader indexes.
              </p>
            </div>
          </li>
          <li className="relative flex gap-3 sm:gap-4">
            <div className={stepMarker}>
              6
            </div>
            <div className="min-w-0 space-y-2 wrap-anywhere">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm font-semibold text-foreground">
                  Taxonomy
                </span>
                <Badge variant="chip">LLM</Badge>
              </div>
              <p className="text-sm prose-copy">
                Claude agents read sections and assign labels with supporting
                quotations. A section can cover several topics, such as
                governing law and forum selection. For tax labels, we also
                identify the paragraph containing the quoted text.
              </p>
            </div>
          </li>
          <li className="relative flex gap-3 sm:gap-4">
            <div
              ref={lastStepRef}
              className={stepMarker}
            >
              7
            </div>
            <div className="min-w-0 space-y-2 wrap-anywhere">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm font-semibold text-foreground">
                  Metadata
                </span>
                <Badge variant="chip">LLM</Badge>
              </div>
              <p className="text-sm prose-copy">
                We extract party names and counsel from the agreement.
                Research agents check deal terms, dates, and industries
                against the agreement, SEC filings, company releases, and
                news reports. This work can proceed before labeling is complete.
              </p>
            </div>
          </li>
        </ol>
      </div>
    </section>
  );
}
