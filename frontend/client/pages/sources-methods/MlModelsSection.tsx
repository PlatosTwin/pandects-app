import { SectionHeader } from "@/components/SectionHeader";
import { Suspense, lazy, type RefObject } from "react";
import { cn } from "@/lib/utils";
import { AdaptiveTooltip } from "@/components/ui/adaptive-tooltip";
import { GITHUB_URL } from "@/components/navigation-links";
import { Card } from "@/components/ui/card";
import { ExternalLink } from "@/components/ui/external-link";
import { formatPercent } from "@/lib/format-utils";
import { Skeleton } from "@/components/ui/skeleton";
import { FINAL_CLASSIFIER_F1, VALIDATION_CLASSIFIER_F1 } from "../classifier-f1";
import type {
  NerEvalData,
  ClassifierEvalData,
  ExhibitEvalData,
} from "@/lib/model-metrics-types";
import { TOOLTIP_PANEL_CLASS } from "./tooltip-panel";

const LazyClassifierEvalMetrics = lazy(() =>
  import("@/components/eval-metrics/ClassifierEvalMetrics").then((mod) => ({
    default: mod.ClassifierEvalMetrics,
  })),
);
const LazyNerEvalMetrics = lazy(() =>
  import("@/components/eval-metrics/NerEvalMetrics").then((mod) => ({
    default: mod.NerEvalMetrics,
  })),
);
const LazyExhibitEvalMetrics = lazy(() =>
  import("@/components/eval-metrics/ExhibitEvalMetrics").then((mod) => ({
    default: mod.ExhibitEvalMetrics,
  })),
);

export type MetricsData = {
  classifier: ClassifierEvalData;
  ner: NerEvalData;
  exhibit: ExhibitEvalData;
};

// Reserved heights for the lazy metrics cards (measured at the 720px docs
// measure and at phone width) so deep links below them do not land short.
const EXHIBIT_MIN_H = "min-h-[820px] sm:min-h-[380px]";
const CLASSIFIER_MIN_H = "min-h-[1040px] sm:min-h-[560px]";
const NER_MIN_H = "min-h-[1270px] sm:min-h-[900px]";

/**
 * Placeholder for a lazy metrics card. `minHeightClass` reserves roughly the
 * rendered height so deep links below the metrics land where they should.
 */
function MetricsSkeleton({
  columns,
  minHeightClass,
}: {
  columns: 2 | 3;
  minHeightClass: string;
}) {
  return (
    <Card className={cn("border-border bg-card p-6", minHeightClass)}>
      <div className="space-y-4">
        <Skeleton className="h-6 w-48 max-w-full" />
        <Skeleton className="h-64 w-full" />
        <div className={cn("grid gap-4", columns === 2 ? "grid-cols-2" : "grid-cols-3")}>
          {Array.from({ length: columns }, (_, index) => (
            <Skeleton key={index} className="h-12 w-full" />
          ))}
        </div>
      </div>
    </Card>
  );
}

export function MlModelsSection({
  metricsRef,
  metricsData,
}: {
  metricsRef: RefObject<HTMLDivElement | null>;
  metricsData: MetricsData | null;
}) {
  const formatMetric = (value: number) => formatPercent(value * 100, 2);

  return (
    <section
      id="ml-models"
      ref={metricsRef}
      className="scroll-mt-32 space-y-4"
      aria-labelledby="ml-models-heading"
    >
      <SectionHeader id="ml-models-heading" title="ML Models" />
      <div className="prose-copy">
        While we'd prefer to outsource all inference tasks to an LLM,
        Pandects is a small-scale operation run on a shoestring budget,
        meaning we don't have the resources to send hundreds of thousands
        of pages of agreements to proprietary LLMs—and as of October 2025,{" "}
        <AdaptiveTooltip
          trigger={
            <button
              type="button"
              className="cursor-help appearance-none rounded-sm bg-transparent p-0 text-inherit underline decoration-dotted underline-offset-4 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
            >
              open-source models
            </button>
          }
          content={
            <>
              We tried DeepSeek R1 on NYU's HPC clusters, and the results
              were less than reliable.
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
        />{" "}
        still made too many mistakes for us to be comfortable using them
        at scale. Our solution: use the latest and greatest LLMs to
        generate high-quality training data from a limited sample of
        agreements and then train up more routine machine learning models
        to do the work we'd otherwise outsource to LLMs.
      </div>
      <p className="prose-copy">
        This section describes the three ML models at the heart of our
        data processing pipeline. The full training code for each model is
        available on{" "}
        <ExternalLink
          href={`${GITHUB_URL}/blob/main/etl/src/etl/models/`}
          className="text-primary underline underline-offset-2 hover:underline"
        >
          GitHub
        </ExternalLink>
        .
      </p>
      <div id="exhibit-model" className="scroll-mt-32 pt-2 space-y-4">
        <h3 className="text-lg font-[550] tracking-tight text-foreground">
          Exhibit Model
        </h3>
        <div className="prose-copy">
          The Exhibit Model takes as inputs filings from the SEC's EDGAR
          database, and for each filing outputs the probability that that
          filing represents a definitive merger agreement. To identify
          filings, we scan the{" "}
          <ExternalLink
            href="https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data#:~:text=Using%20the%20EDGAR%20index%20files"
            className="text-primary underline underline-offset-2 hover:underline"
          >
            SEC's daily index files
          </ExternalLink>
          , identify all filings that match target form types (all forms
          except for S-8 and ABS-EE), filter filings by scanning for
          keywords indicating "Material Definitive Agreement" entries,
          scrape each filing's index page to extract Exhibit 10.* and 2.*
          links, fetch and render the exhibit content as text, and use the
          Exhibit Model to classify candidates.
        </div>
        <ul className="list-disc ml-6 space-y-4 prose-copy">
          <li className="space-y-2">
            <div>
              <strong>Architecture:</strong> The Exhibit Model is a tuned
              logistic-regression classifier over three feature blocks:
              (1) <em>document-level features</em> such as opening title
              phrases, hard-negative phrase counts, document length, and
              M&A keyword density; (2){" "}
              <em>hashed word- and character-level TF-IDF features</em>;
              and (3) <em>similarity features</em> capturing max, mean,
              and median cosine similarity to the training agreement
              corpus. We also apply a minimum-length hard-negative rule
              and use a tuned decision threshold of{" "}
              <span className="font-mono text-sm text-foreground">
                0.96
              </span>
              .
            </div>
          </li>
          <li className="space-y-2">
            <div>
              <strong>Training corpus:</strong> We begin with{" "}
              <strong>8,889</strong> labeled exhibits:{" "}
              <strong>7,919</strong> positives and <strong>970</strong>{" "}
              negatives. After dropping <strong>23</strong> short positive
              exhibits to align the training set with the model&apos;s
              minimum-length hard-negative rule, we split the remaining{" "}
              <strong>8,866</strong> exhibits with a stable manifest into{" "}
              <strong>6,206</strong> training exhibits,{" "}
              <strong>886</strong> validation exhibits, and{" "}
              <strong>1,774</strong> holdout test exhibits.
            </div>
          </li>
        </ul>
        <div className="prose-copy">
          Note that the class distributions in training and evaluation are
          not representative of the class distribution in practice, where
          the Exhibit Model sees primarily irrelevant filings—one reason
          we tune for higher precision. Also, the metrics below are for
          the Exhibit Model itself, not for the end-to-end staging
          pipeline, which uses deterministic rules to pre-screen filings
          before they reach the Exhibit Model. That said, in a random
          sample of <strong>699</strong> non-Exhibit 99 agreements from
          the DMA Corpus from 2015 onwards, <strong>694</strong>{" "}
          agreements (99.3%) made it through pre-screening, so it is the
          Exhibit Model—not the earlier deterministic filtering—that does
          the important selection work.
        </div>
        {metricsData ? (
          <Suspense
            fallback={
              <MetricsSkeleton columns={2} minHeightClass={EXHIBIT_MIN_H} />
            }
          >
            <LazyExhibitEvalMetrics data={metricsData.exhibit} />
          </Suspense>
        ) : (
          <MetricsSkeleton columns={2} minHeightClass={EXHIBIT_MIN_H} />
        )}
      </div>
      <div
        id="page-classifier-model"
        className="scroll-mt-32 pt-2 space-y-4"
      >
        <h3 className="text-lg font-[550] tracking-tight text-foreground">
          Page Classifier Model
        </h3>
        <div className="prose-copy">
          The Page Classifier takes as inputs pages from filings
          identified as definitive merger agreements and outputs for each
          page the probability that that page belongs to each one of five
          classes, along with the actual predicted class. We retain the
          probabilities for the classes to enable validation of
          low-confidence pages.
        </div>
        <ul className="list-disc ml-6 space-y-4 prose-copy">
          <li className="space-y-2">
            <div>
              <strong>Architecture:</strong> The Page Classifier Model is
              a document-level monotonic CRF that combines its own page
              features with page-level judgments from{" "}
              <a
                href="https://typesafe.ai/"
                target="_blank"
                rel="noopener noreferrer"
                className="text-primary underline underline-offset-2 hover:underline"
              >
                TypeSafe
              </a>
              &apos;s Jev model:
              <ol className="list-decimal space-y-1 pl-5">
                <li>
                  Each page is featurized with positional, structural, and
                  lexical signals, including relative page position,
                  heading patterns, TOC dots, signature and witness
                  markers, annex and appendix anchors, and compact TF-IDF
                  word features.
                </li>
                <li>
                  Jev reads each page together with its position in the
                  document and the end of the previous page and start of
                  the next, and returns probabilities that the page
                  belongs to each of the five classes, that it is the
                  agreement&apos;s main signature page, and that an
                  attachment (an exhibit, annex, or schedule) starts on
                  it. These probabilities are added to the page&apos;s CRF
                  features.
                </li>
                <li>
                  A constrained CRF predicts the full page sequence in one
                  pass while enforcing monotonic transitions through{" "}
                  <span className="font-mono text-sm text-foreground">
                    front_matter
                  </span>
                  ,{" "}
                  <span className="font-mono text-sm text-foreground">
                    toc
                  </span>
                  ,{" "}
                  <span className="font-mono text-sm text-foreground">
                    body
                  </span>
                  ,{" "}
                  <span className="font-mono text-sm text-foreground">
                    sig
                  </span>
                  , and{" "}
                  <span className="font-mono text-sm text-foreground">
                    back_matter
                  </span>
                  .
                </li>
                <li>
                  Two guards then check the predicted sequence against
                  Jev&apos;s judgments. Back matter may begin only where
                  Jev sees an attachment start or right after a signature
                  page, and body may not run on into an attachment that
                  Jev sees starting right after the main signature block,
                  which catches exhibits that are themselves full
                  agreements. When a check fails, the sequence is decoded
                  again with the offending labels blocked.
                </li>
              </ol>
            </div>
          </li>
          <li className="space-y-2">
            <div>
              <strong>Training corpus:</strong> We train the page CRF on
              the full set of{" "}
              <AdaptiveTooltip
                trigger={
                  <button
                    type="button"
                    className="cursor-help appearance-none rounded-sm bg-transparent p-0 text-inherit underline decoration-dotted underline-offset-4 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
                  >
                    <strong>61,825</strong>
                  </button>
                }
                content={
                  <>
                    Did we really label 61,825 pages by hand? Yes—but it
                    wasn't that bad. We had GPT build us a custom labeling
                    interface that allowed us to select all body pages in
                    a single go, so adding agreements was much faster than
                    labeling every page one by one.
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
              />{" "}
              manually labeled pages across 606 agreements, grouped by
              agreement and split with a stable manifest stratified by
              announcement year and agreement type. We audit these labels
              wherever a model disagrees with them; the October 2026 audit
              corrected 113 pages in 7 agreements.
            </div>
          </li>
        </ul>

        <p className="prose-copy">
          Below are model performance metrics for the validation run (fit
          on the train split) and the final holdout test run (fit on train
          and validation), both with Jev features and guards. The model
          reaches a macro F1 of{" "}
          <strong>{formatMetric(VALIDATION_CLASSIFIER_F1)}</strong> on
          validation and{" "}
          <strong>{formatMetric(FINAL_CLASSIFIER_F1)}</strong> on the final
          test split, against 98.45% for the same CRF trained on the same
          pages without Jev, with most remaining errors at the
          body/back-matter boundary.
        </p>
        {metricsData ? (
          <Suspense
            fallback={
              <MetricsSkeleton columns={3} minHeightClass={CLASSIFIER_MIN_H} />
            }
          >
            <LazyClassifierEvalMetrics data={metricsData.classifier} />
          </Suspense>
        ) : (
          <MetricsSkeleton columns={3} minHeightClass={CLASSIFIER_MIN_H} />
        )}
      </div>
      <div id="tagging-model" className="scroll-mt-32 pt-2 space-y-4">
        <h3 className="text-lg font-[550] tracking-tight text-foreground">
          Tagging Model
        </h3>
        <div className="prose-copy">
          The Tagging Model is the heart of our pipeline. It takes as
          inputs plain-text body pages—as identified via the Page
          Classifier model—and outputs text with Article, Section, and
          Page entities tagged. We then concatenate all pages and use the
          tags to create XML. We also persist low-confidence token spans
          for downstream review and AI-assisted reconciliation.
        </div>
        <ul className="list-disc ml-6 space-y-4 prose-copy">
          <li className="space-y-2">
            <div>
              <strong>Architecture:</strong> The Tagging Model fine-tunes{" "}
              <ExternalLink
                href="https://huggingface.co/blog/modernbert"
                className="text-primary underline underline-offset-2 hover:underline"
              >
                <span className="font-mono text-sm text-foreground">
                  ModernBERT-base
                </span>
              </ExternalLink>{" "}
              for token-level labeling of Article, Section, and Page
              entities. The current production recipe uses an independent
              decoder, a lightweight auxiliary boundary head for Article
              and Section start/end detection, focal token loss, preserved
              input casing, and boundary-mix sampling over fixed-length
              token windows. At inference time, overlapping windows are
              stitched by averaging logits, decoded on the first sub-word
              token of each word (as in training), and lightly repaired
              into legal BIO-style sequences before tags are rendered back
              into the page text. Every entity start opens a new tag, so
              two adjacent headings of the same kind stay separate. We use
              BIOE tags for Articles and Sections, plus BIOES-style tags
              for Pages.
            </div>
          </li>
          <li className="space-y-2">
            <div>
              <strong>Training corpus:</strong> We used{" "}
              <span className="font-mono text-sm text-foreground">
                gpt-5.1
              </span>{" "}
              to create a page-level structural tagging corpus of{" "}
              <strong>11,022</strong> agreement pages (
              <span className="font-mono text-sm text-foreground">
                body
              </span>{" "}
              pages only) drawn from <strong>311</strong> agreements. Of
              those, <strong>6,909</strong> pages contain at least one
              structural tag and <strong>4,113</strong> are clean
              negatives. We further augmented the corpus with{" "}
              <strong>35,038</strong> pages from <strong>443</strong>{" "}
              agreements that an earlier version of the Tagging Model
              labeled and that passed the same XML validator, for a total
              corpus of <strong>46,060</strong> pages from{" "}
              <strong>754</strong> agreements; the full corpus contains{" "}
              <strong>7,061</strong> pages with Article tags and{" "}
              <strong>30,235</strong> pages with Section tags. We also
              designated <strong>2,865</strong> pages to{" "}
              <AdaptiveTooltip
                trigger={
                  <button
                    type="button"
                    className="cursor-help appearance-none rounded-sm bg-transparent p-0 text-inherit underline decoration-dotted underline-offset-4 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
                  >
                    upsample Article entities
                  </button>
                }
                content={
                  <>
                    Article spans are structurally rarer and more brittle
                    at the exact end boundary than Section spans. We
                    therefore marked 2,865 Article-heavy pages for
                    targeted sampling in training so the model saw more of
                    those heading patterns.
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
              . We split the corpus by <strong>agreement</strong>, not by
              page, so that pages from the same agreement never land in
              both train and holdout sets. The fixed manifests contain{" "}
              <strong>39,416</strong> train pages across{" "}
              <strong>664</strong> agreements, <strong>3,335</strong>{" "}
              validation pages across <strong>45</strong> agreements, and{" "}
              <strong>3,309</strong> test pages across <strong>45</strong>{" "}
              agreements; the test split is reserved for final evaluation
              only. All 2,865 Article-oversampled pages remain train-only
              so model comparisons run on the same agreement-level
              partitions without leakage.
            </div>
          </li>
        </ul>

        {metricsData ? (
          <Suspense
            fallback={
              <MetricsSkeleton columns={3} minHeightClass={NER_MIN_H} />
            }
          >
            <LazyNerEvalMetrics data={metricsData.ner} />
          </Suspense>
        ) : (
          <MetricsSkeleton columns={3} minHeightClass={NER_MIN_H} />
        )}
      </div>
    </section>
  );
}
