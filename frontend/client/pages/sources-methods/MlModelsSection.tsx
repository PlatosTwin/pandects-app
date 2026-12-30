import { LazyPart } from "@/components/LazyPart";
import { SectionHeader } from "@/components/SectionHeader";
import { lazy, type RefObject } from "react";
import { cn } from "@/lib/utils";
import { GITHUB_URL } from "@/components/navigation-links";
import { Card } from "@/components/ui/card";
import { ExternalLink } from "@/components/ui/external-link";
import { formatPercent } from "@/lib/format-utils";
import { Skeleton } from "@/components/ui/skeleton";
import { FINAL_CLASSIFIER_F1, VALIDATION_CLASSIFIER_F1 } from "../classifier-f1";

// Each table loads with its figures, so one message covers both.
const LazyClassifierEvalMetrics = lazy(async () => {
  const [{ ClassifierEvalMetrics }, { classifierEvalData }] = await Promise.all([
    import("@/components/eval-metrics/ClassifierEvalMetrics"),
    import("./sources-methods-metrics"),
  ]);
  return { default: () => <ClassifierEvalMetrics data={classifierEvalData} /> };
});
const LazyNerEvalMetrics = lazy(async () => {
  const [{ NerEvalMetrics }, { nerEvalData }] = await Promise.all([
    import("@/components/eval-metrics/NerEvalMetrics"),
    import("./sources-methods-metrics"),
  ]);
  return { default: () => <NerEvalMetrics data={nerEvalData} /> };
});
const LazyExhibitEvalMetrics = lazy(async () => {
  const [{ ExhibitEvalMetrics }, { exhibitEvalData }] = await Promise.all([
    import("@/components/eval-metrics/ExhibitEvalMetrics"),
    import("./sources-methods-metrics"),
  ]);
  return { default: () => <ExhibitEvalMetrics data={exhibitEvalData} /> };
});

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
  showMetrics,
}: {
  metricsRef: RefObject<HTMLDivElement | null>;
  showMetrics: boolean;
}) {
  const formatMetric = (value: number) => formatPercent(value * 100, 2);

  return (
    <section
      id="ml-models"
      ref={metricsRef}
      className="scroll-mt-32 space-y-4"
      aria-labelledby="ml-models-heading"
    >
      <SectionHeader id="ml-models-heading" title="ML models" />
      <p className="prose-copy">
        We evaluate exhibit selection, page classification, and tagging
        separately. Each score describes one step. Overall coverage also
        depends on which filings we screen and which documents we can
        process. The{" "}
        <ExternalLink
          href={`${GITHUB_URL}/tree/main/etl/src/etl/models/`}
          className="text-primary underline underline-offset-2"
        >
          model code
        </ExternalLink>{" "}
        is on GitHub.
      </p>
      <div id="exhibit-model" className="scroll-mt-32 pt-2 space-y-4">
        <h3 className="text-lg font-[550] tracking-tight text-foreground">
          Exhibit model
        </h3>
        <div className="prose-copy">
          We start with the{" "}
          <ExternalLink
            href="https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data"
            className="text-primary underline underline-offset-2"
          >
            SEC’s daily indexes
          </ExternalLink>
          . We screen 14 form types, including 8-K, 10-K, 10-Q, and S-4.
          A filing passes the initial screen if it reports entry into a
          material definitive agreement or has an exhibit description
          matching Exhibit 2 or 10. The model then scores individual
          exhibits, including numbered variants such as Exhibit 2.1.
        </div>
        <ul className="list-disc ml-6 space-y-4 prose-copy">
          <li>
            <strong>Architecture.</strong> A logistic regression combines
            document features such as the opening title and length, word
            and character TF-IDF features, and similarity to training
            agreements. An exhibit needs at least 20,000 characters of
            rendered text and a score of at least 0.96 to pass.
          </li>
          <li>
            <strong>Evaluation.</strong> Of 8,889 labeled exhibits, 23
            positive examples fell below the length cutoff. We split the
            remaining 8,866 into 6,206 training, 886 validation, and 1,774
            test exhibits. Precision, recall, and F1 in the summary refer to
            the M&amp;A class. Recall excludes the 23 short agreements.
            Precision can be lower in practice because agreements make
            up a smaller share of the exhibits we screen.
          </li>
        </ul>
        {showMetrics ? (
          <LazyPart
            name="This table"
            className={EXHIBIT_MIN_H}
            fallback={<MetricsSkeleton columns={2} minHeightClass={EXHIBIT_MIN_H} />}
          >
            <LazyExhibitEvalMetrics />
          </LazyPart>
        ) : (
          <MetricsSkeleton columns={2} minHeightClass={EXHIBIT_MIN_H} />
        )}
      </div>
      <div
        id="page-classifier-model"
        className="scroll-mt-32 pt-2 space-y-4"
      >
        <h3 className="text-lg font-[550] tracking-tight text-foreground">
          Page classifier model
        </h3>
        <div className="prose-copy">
          A conditional random field (CRF) predicts a sequence of page
          labels for each agreement. It uses page position, headings,
          signature lines, and other text features, together with
          judgments from the Jev model by{" "}
          <ExternalLink
            href="https://typesafe.ai/"
            className="text-primary underline underline-offset-2"
          >
            TypeSafe
          </ExternalLink>
          . Jev sees each page and context from adjacent pages.
        </div>
        <ul className="list-disc ml-6 space-y-4 prose-copy">
          <li>
            <strong>Page order.</strong> The model progresses from front
            matter (FM) through the table of contents (TOC), body (BDY),
            signatures (SIG), and back matter (BM). It can skip classes.
            Additional checks use Jev’s signals for signatures and the
            start of attachments to keep attached forms out of the body.
          </li>
          <li>
            <strong>Evaluation.</strong> The labeled corpus contains
            61,825 pages from 606 agreements. We kept each agreement in
            one split. The validation run used the training split alone.
            For the final test, we trained on 492 agreements across the
            training and validation splits and held out 114 agreements.
          </li>
        </ul>
        <p className="prose-copy">
          We give each page class equal weight in the summary precision,
          recall, and F1 scores. Macro F1 was{" "}
          <strong>{formatMetric(VALIDATION_CLASSIFIER_F1)}</strong> on
          validation and <strong>{formatMetric(FINAL_CLASSIFIER_F1)}</strong>{" "}
          on the final test. Most remaining errors confused body pages
          with back matter.
        </p>
        {showMetrics ? (
          <LazyPart
            name="This table"
            className={CLASSIFIER_MIN_H}
            fallback={<MetricsSkeleton columns={3} minHeightClass={CLASSIFIER_MIN_H} />}
          >
            <LazyClassifierEvalMetrics />
          </LazyPart>
        ) : (
          <MetricsSkeleton columns={3} minHeightClass={CLASSIFIER_MIN_H} />
        )}
      </div>
      <div id="tagging-model" className="scroll-mt-32 pt-2 space-y-4">
        <h3 className="text-lg font-[550] tracking-tight text-foreground">
          Tagging model
        </h3>
        <div className="prose-copy">
          We fine-tuned{" "}
          <ExternalLink
            href="https://huggingface.co/blog/modernbert"
            className="text-primary underline underline-offset-2"
          >
            ModernBERT-base
          </ExternalLink>{" "}
          to identify article headings, section headings, and page
          numbers on body pages. The tagger has a separate limit of 4,096
          words per page, including numbers. The evaluated model lowercased
          ASCII letters for input.
          The tags go back into the original text.
        </div>
        <ul className="list-disc ml-6 space-y-4 prose-copy">
          <li>
            <strong>Training data.</strong> GPT-5.1 labeled 11,022 pages
            from 311 agreements. An earlier tagger supplied another
            35,038 pages from 443 agreements that passed XML validation.
            We split the 46,060 pages by agreement. The training set had
            39,416 pages from 664 agreements. The validation and test sets
            had 3,335 and 3,309 pages, respectively, from 45 agreements each.
          </li>
          <li>
            <strong>Evaluation.</strong> The April 2026 results below
            predate an October 2026 change to how the tagger decodes words
            split into multiple tokens. Strict scoring requires the exact
            boundaries and entity type. Lenient scoring allows overlapping
            spans of the same type, with each prediction matched at most once.
          </li>
        </ul>
        {showMetrics ? (
          <LazyPart
            name="This table"
            className={NER_MIN_H}
            fallback={<MetricsSkeleton columns={3} minHeightClass={NER_MIN_H} />}
          >
            <LazyNerEvalMetrics />
          </LazyPart>
        ) : (
          <MetricsSkeleton columns={3} minHeightClass={NER_MIN_H} />
        )}
      </div>
    </section>
  );
}
