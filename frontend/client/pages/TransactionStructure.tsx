import { useMemo } from "react";
import { Link, useLocation, useParams } from "react-router-dom";

import { PageShell } from "@/components/PageShell";
import { EmptyState, ErrorState } from "@/components/StateMessage";
import {
  TransactionChartDiagram,
  TransactionChartKey,
  TransactionChartLegend,
  entityTypeLine,
} from "@/components/TransactionChartDiagram";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Eyebrow } from "@/components/ui/eyebrow";
import { Skeleton } from "@/components/ui/skeleton";
import { useAgreementSections } from "@/hooks/use-agreement";
import { useTransactionChart } from "@/hooks/use-transaction-chart";
import { buildAgreementHref } from "@/lib/agreement-links";
import { formatDateValue } from "@/lib/format-utils";
import {
  buildChartPanels,
  type LayoutPanel,
} from "@/lib/transaction-chart-layout";
import { isTransactionChartsEnabled } from "@/lib/transaction-charts";
import {
  ENTITY_ROLE_LABELS,
  STRUCTURE_FEATURE_LABELS,
  STRUCTURE_TYPE_LABELS,
  type TransactionChart,
} from "@shared/transaction-chart";

/** The page's reading measure (PageShell "docs"). Drawings may be wider. */
const READING_MEASURE = 720;

function PanelFrame({
  panel,
  label,
  frameWidth,
}: {
  panel: LayoutPanel;
  label: string;
  frameWidth: number;
}) {
  return (
    <div
      // A drawing wider than the reading measure breaks out of it, centered,
      // and every drawing on the page uses the same frame width.
      className="relative left-1/2 -translate-x-1/2 rounded-lg border border-border bg-card shadow-raised"
      style={{ width: `min(${frameWidth}px, calc(100vw - 2rem))` }}
    >
      <TransactionChartDiagram panel={panel} label={label} />
      <div className="border-t border-border/50 px-4 py-2.5">
        <TransactionChartKey showFlows={panel.kind === "step"} />
      </div>
    </div>
  );
}

function ChartBody({
  chart,
  agreementUuid,
}: {
  chart: TransactionChart;
  agreementUuid: string;
}) {
  const location = useLocation();
  const panels = useMemo(() => buildChartPanels(chart), [chart]);
  const { sections } = useAgreementSections(agreementUuid);
  const sectionTitle = useMemo(() => {
    const titles = new Map<string, string>();
    for (const section of sections) {
      const title = section.section_title || section.article_title;
      if (section.section_uuid && title)
        titles.set(section.section_uuid, title);
    }
    return titles;
  }, [sections]);
  const frameWidth = Math.max(
    READING_MEASURE,
    ...panels.map((panel) => panel.width),
  );
  const stepCount = chart.steps.length;

  return (
    <div className="space-y-12">
      <section aria-label="Summary">
        <div className="flex flex-wrap items-center gap-2">
          <Badge variant="outline">
            {STRUCTURE_TYPE_LABELS[chart.structure_type]}
          </Badge>
          {chart.features.map((feature) => (
            <Badge key={feature} variant="secondary">
              {STRUCTURE_FEATURE_LABELS[feature]}
            </Badge>
          ))}
        </div>
        <p className="mt-3 text-base text-foreground">{chart.summary}</p>
      </section>

      {panels.map((panel) => {
        const step = panel.step;
        const heading = step ? step.title : "Post-closing structure";
        const eyebrow = step
          ? `Step ${step.order} of ${stepCount}${step.timing ? ` · ${step.timing}` : ""}`
          : "After closing";
        return (
          <section
            key={panel.key}
            aria-labelledby={`panel-${panel.key}`}
            className="space-y-4"
          >
            <div>
              <Eyebrow className="mb-1">{eyebrow}</Eyebrow>
              <h2 id={`panel-${panel.key}`}>{heading}</h2>
              {step ? (
                <p className="mt-2 text-sm text-foreground/80">
                  {step.description}
                </p>
              ) : null}
            </div>
            <PanelFrame
              panel={panel}
              frameWidth={frameWidth}
              label={
                step
                  ? `Step ${step.order}: ${step.title}`
                  : "Post-closing structure"
              }
            />
            <TransactionChartLegend panel={panel} />
            {step && step.sections.length > 0 ? (
              <p className="text-xs text-muted-foreground">
                Provided for in:{" "}
                {step.sections.map((sectionUuid, index) => (
                  <span key={sectionUuid}>
                    {index > 0 ? "; " : ""}
                    <Link
                      className="text-primary underline-offset-2 hover:underline"
                      to={buildAgreementHref({
                        agreementUuid,
                        sectionUuid,
                        from: location,
                      })}
                    >
                      {sectionTitle.get(sectionUuid) ?? `Section ${index + 1}`}
                    </Link>
                  </span>
                ))}
              </p>
            ) : null}
          </section>
        );
      })}

      <section aria-labelledby="chart-parties" className="space-y-3">
        <h2 id="chart-parties">Parties</h2>
        <dl className="divide-y divide-border/50 border-y border-border/50">
          {chart.entities.map((entity) => (
            <div
              key={entity.id}
              className="grid gap-x-4 gap-y-0.5 py-2 text-sm sm:grid-cols-[160px_minmax(0,1fr)]"
            >
              <dt className="text-xs font-medium uppercase tracking-wide text-muted-foreground sm:pt-0.5">
                {entity.term ?? ENTITY_ROLE_LABELS[entity.role]}
              </dt>
              <dd className="min-w-0">
                <span className="font-medium text-foreground">
                  {entity.name}
                </span>
                {entityTypeLine(entity) ? (
                  <span className="text-muted-foreground">
                    {" "}
                    · {entityTypeLine(entity)}
                  </span>
                ) : null}
                {entity.note ? (
                  <span className="block text-xs text-muted-foreground">
                    {entity.note}
                  </span>
                ) : null}
              </dd>
            </div>
          ))}
        </dl>
      </section>

      {chart.notes.length > 0 ? (
        <section aria-labelledby="chart-notes" className="space-y-2">
          <h2 id="chart-notes">Notes</h2>
          <ul className="list-disc space-y-1.5 pl-5 text-sm text-foreground/80">
            {chart.notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        </section>
      ) : null}

      {chart.uncertainty.length > 0 ? (
        <section aria-labelledby="chart-open-points" className="space-y-2">
          <h2 id="chart-open-points">Not shown or not confirmed</h2>
          <ul className="list-disc space-y-1.5 pl-5 text-sm text-foreground/80">
            {chart.uncertainty.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </section>
      ) : null}

      <p className="border-t border-border/50 pt-4 text-xs text-muted-foreground">
        This chart was prepared from the agreement text by an AI model and
        checked by software for internal consistency. It is not legal advice.
        Read the cited sections before you rely on it.
      </p>
    </div>
  );
}

/** `/agreements/:agreementUuid/transaction-structure` */
export default function TransactionStructurePage() {
  const { agreementUuid } = useParams<{ agreementUuid: string }>();
  const enabled = isTransactionChartsEnabled();
  const query = useTransactionChart(agreementUuid, enabled);
  const data = query.data ?? null;
  const agreementHref = agreementUuid
    ? buildAgreementHref({ agreementUuid })
    : "/search";
  const openAgreement = (
    <Button asChild variant="outline" size="sm">
      <Link to={agreementHref}>Open agreement</Link>
    </Button>
  );

  const agreement = data?.agreement;
  const title = agreement?.target ?? "Transaction structure";
  const description = agreement
    ? [
        agreement.acquirer ? `Acquirer: ${agreement.acquirer}` : null,
        agreement.filing_date
          ? `Filed ${formatDateValue(agreement.filing_date)}`
          : null,
      ]
        .filter(Boolean)
        .join(" · ")
    : undefined;

  let body;
  if (enabled && query.isPending) {
    body = (
      <div className="space-y-4" aria-busy="true">
        <Skeleton className="h-5 w-48" />
        <Skeleton className="h-16 w-full" />
        <Skeleton className="h-72 w-full" />
      </div>
    );
  } else if (query.error) {
    body = (
      <ErrorState error={query.error} onRetry={() => void query.refetch()} />
    );
  } else if (data?.status === "ok" && data.chart && agreementUuid) {
    body = <ChartBody chart={data.chart} agreementUuid={agreementUuid} />;
  } else {
    body = (
      <EmptyState
        title="No structure chart for this agreement"
        body="A chart has not been prepared for this agreement yet."
        action={openAgreement}
      />
    );
  }

  return (
    <PageShell
      layout="docs"
      eyebrow="Transaction structure"
      title={
        <span className="block truncate" title={title}>
          {title}
        </span>
      }
      description={description || undefined}
      actions={data?.status === "ok" ? openAgreement : undefined}
    >
      {body}
    </PageShell>
  );
}
