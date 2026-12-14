import { Suspense, lazy, useEffect, useId, useMemo, useState } from "react";
import { ChartPanel } from "@/components/ChartPanel";
import {
  OverviewMetricLabel,
  StageLabel,
} from "@/components/agreement-index/OverviewTooltips";
import { EmptyState, ErrorState } from "@/components/StateMessage";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type {
  AgreementDealTypeYearRow,
  AgreementStatusYearRow,
  MetadataFieldCoverageRow,
} from "@shared/insights";
import {
  buildDealTypeChartData,
  buildDealTypeSeries,
  buildDealTypeTotals,
  buildStagedChartData,
  buildStagedSummaryMetrics,
  buildStageSummaryRows,
  computeXmlAwaitingValidationPct,
  getYearRange,
  sumStagedTotals,
} from "@/lib/agreement-index-overview";
import { cn } from "@/lib/utils";
import { buildYearAxisGuides } from "@/lib/year-axis";
import { useIsMobile } from "@/hooks/use-mobile";
import {
  useAgreementDealTypesSummary,
  useAgreementStatusSummary,
} from "@/hooks/use-insights";

const ProcessingStatusChart = lazy(() =>
  import("@/components/AgreementIndexCharts").then((mod) => ({
    default: mod.ProcessingStatusChart,
  })),
);
const DealTypesChart = lazy(() =>
  import("@/components/AgreementIndexCharts").then((mod) => ({
    default: mod.DealTypesChart,
  })),
);

const EMPTY_STATUS_ROWS: AgreementStatusYearRow[] = [];
const EMPTY_FIELD_COVERAGE: MetadataFieldCoverageRow[] = [];
const EMPTY_DEAL_TYPE_ROWS: AgreementDealTypeYearRow[] = [];

type DealTypeChartMode = "count" | "percent";

const DEAL_TYPE_MODE_OPTIONS = [
  { value: "count", label: "Counts" },
  { value: "percent", label: "100%" },
] as const satisfies ReadonlyArray<{ value: DealTypeChartMode; label: string }>;

/** Chart height, shared by the lazy chart and its fallback so nothing shifts. */
const CHART_HEIGHT_CLASS = "h-[240px] w-full sm:h-[300px] lg:h-[340px]";


/**
 * True once `ref` comes within `rootMargin` of the viewport, then stays true.
 * Without IntersectionObserver (old browsers, tests) it is true at once.
 */
function useNearViewport<T extends Element>(rootMargin = "300px") {
  // A callback ref (state) rather than useRef, so the effect reruns on attach.
  const [node, ref] = useState<T | null>(null);
  const [near, setNear] = useState(
    () => typeof IntersectionObserver === "undefined",
  );
  useEffect(() => {
    if (near || !node) return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setNear(true);
          observer.disconnect();
        }
      },
      { rootMargin },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [near, node, rootMargin]);
  return [ref, near] as const;
}


export function AgreementIndexOverview() {
  const isMobile = useIsMobile();
  const [dealTypeChartMode, setDealTypeChartMode] =
    useState<DealTypeChartMode>("count");
  const stagedChartDescriptionId = useId();
  const stagedChartTableId = useId();
  const dealTypeChartDescriptionId = useId();
  const dealTypeChartTableId = useId();
  const stagedTitleId = useId();
  const dealTypeTitleId = useId();
  // The deal-types panel sits below the fold: fetch its data as it nears view.
  const [dealTypesPanelRef, dealTypesPanelNear] = useNearViewport<HTMLDivElement>();
  const statusSummaryQuery = useAgreementStatusSummary();
  const statusSummaryData = statusSummaryQuery.data;
  const statusSummary = statusSummaryData?.years ?? EMPTY_STATUS_ROWS;
  const statusSummaryLoading = statusSummaryQuery.isLoading;
  const statusSummaryError = statusSummaryQuery.error;
  const statusSummaryMetadataCoveredAgreements =
    statusSummaryData?.metadata_covered_agreements ?? null;
  const statusSummaryMetadataCoveragePct = statusSummaryData?.metadata_coverage_pct ?? null;
  const statusSummaryMetadataFieldCoverage =
    statusSummaryData?.metadata_field_coverage ?? EMPTY_FIELD_COVERAGE;
  const statusSummaryTaxonomyCoveredSections =
    statusSummaryData?.taxonomy_covered_sections ?? null;
  const statusSummaryTaxonomyCoveragePct = statusSummaryData?.taxonomy_coverage_pct ?? null;
  const dealTypeSummaryQuery = useAgreementDealTypesSummary({ enabled: dealTypesPanelNear });
  const dealTypeSummary = dealTypeSummaryQuery.data?.years ?? EMPTY_DEAL_TYPE_ROWS;
  const dealTypeSummaryLoading = dealTypeSummaryQuery.isLoading;
  const dealTypeSummaryLoaded = dealTypeSummaryQuery.isLoaded;
  const dealTypeSummaryError = dealTypeSummaryQuery.error;

  const stagedChartData = useMemo(
    () => buildStagedChartData(statusSummary),
    [statusSummary],
  );
  const stagedTotals = useMemo(
    () => sumStagedTotals(stagedChartData),
    [stagedChartData],
  );
  const stagedSummaryMetrics = useMemo(
    () =>
      buildStagedSummaryMetrics({
        stagedTotals,
        statusSummaryMetadataCoveredAgreements,
        statusSummaryMetadataCoveragePct,
        statusSummaryTaxonomyCoveredSections,
        statusSummaryTaxonomyCoveragePct,
      }),
    [
      stagedTotals,
      statusSummaryMetadataCoveredAgreements,
      statusSummaryMetadataCoveragePct,
      statusSummaryTaxonomyCoveredSections,
      statusSummaryTaxonomyCoveragePct,
    ],
  );
  const stagedPrimarySummaryMetrics = stagedSummaryMetrics.slice(0, 4);
  const stagedSecondarySummaryMetrics = stagedSummaryMetrics.slice(4);
  const stagedYearRange = useMemo(
    () => getYearRange(stagedChartData),
    [stagedChartData],
  );
  const showSourceSplit =
    stagedYearRange !== null &&
    stagedYearRange.minYear <= 2020 &&
    stagedYearRange.maxYear >= 2021;
  const stagedYearTicks = useMemo(
    () =>
      stagedChartData.length > 0
        ? buildYearAxisGuides(stagedChartData).majorYears
        : undefined,
    [stagedChartData],
  );
  const dealTypeSeries = useMemo(
    () => buildDealTypeSeries(dealTypeSummary),
    [dealTypeSummary],
  );
  const dealTypeChartData = useMemo(
    () => buildDealTypeChartData(dealTypeSeries, dealTypeSummary),
    [dealTypeSeries, dealTypeSummary],
  );
  const dealTypeTotals = useMemo(
    () => buildDealTypeTotals(dealTypeSeries),
    [dealTypeSeries],
  );
  const dealTypeYearRange = useMemo(
    () => getYearRange(dealTypeChartData),
    [dealTypeChartData],
  );
  const showDealTypeSourceSplit =
    dealTypeYearRange !== null &&
    dealTypeYearRange.minYear <= 2020 &&
    dealTypeYearRange.maxYear >= 2021;
  const dealTypeYearTicks = useMemo(
    () =>
      dealTypeChartData.length > 0
        ? buildYearAxisGuides(dealTypeChartData).majorYears
        : undefined,
    [dealTypeChartData],
  );
  const stageSummaryRows = useMemo(
    () => buildStageSummaryRows(statusSummary),
    [statusSummary],
  );
  const xmlAwaitingValidationPct = useMemo(
    () => computeXmlAwaitingValidationPct(stageSummaryRows, stagedTotals),
    [stageSummaryRows, stagedTotals],
  );

  const renderMetricLabel = (label: string, metricKey: string) => (
    <OverviewMetricLabel
      label={label}
      metricKey={metricKey}
      statusSummaryMetadataFieldCoverage={statusSummaryMetadataFieldCoverage}
      xmlAwaitingValidationPct={xmlAwaitingValidationPct}
    />
  );

  const renderStagedChart = (className?: string) => (
    <Suspense
      fallback={<Skeleton className={CHART_HEIGHT_CLASS} />}
    >
      <ProcessingStatusChart
        className={className}
        data={stagedChartData}
        describedBy={stagedChartDescriptionId}
        isMobile={isMobile}
        showSourceSplit={showSourceSplit}
        tableId={stagedChartTableId}
        yearRange={stagedYearRange}
        yearTicks={stagedYearTicks}
      />
    </Suspense>
  );

  const renderStagedSummaryTable = (className?: string) => (
    <div className={className}>
      <div className="grid gap-2 sm:hidden">
        {stagedSummaryMetrics.map((metric) => (
          <dl
            key={metric.key}
            className="rounded-lg border border-border p-3"
          >
            <dt className="text-xs font-semibold text-muted-foreground">
              {renderMetricLabel(metric.label, metric.key)}
            </dt>
            <dd className="mt-1 text-base font-semibold text-foreground">
              {typeof metric.value === "number"
                ? metric.value.toLocaleString("en-US")
                : metric.value}
            </dd>
            <dd className="text-xs text-muted-foreground">{metric.detail}</dd>
          </dl>
        ))}
      </div>
      <div className="hidden overflow-x-auto rounded-lg border border-border sm:grid">
        <div className="grid min-w-[520px] grid-cols-4">
          {stagedPrimarySummaryMetrics.map((metric, index) => (
            <div
              key={metric.key}
              className={cn("p-4", index > 0 && "border-l border-border")}
            >
              <div className="text-xs font-semibold text-muted-foreground">
                {renderMetricLabel(metric.label, metric.key)}
              </div>
              <div className="mt-2 text-base font-semibold text-foreground">
                {typeof metric.value === "number"
                  ? metric.value.toLocaleString("en-US")
                  : metric.value}
              </div>
              <div className="text-xs text-muted-foreground">
                {metric.detail}
              </div>
            </div>
          ))}
        </div>
        <div className="grid min-w-[520px] grid-cols-2 border-t border-border">
          {stagedSecondarySummaryMetrics.map((metric, index) => (
            <div
              key={metric.key}
              className={cn("p-4", index > 0 && "border-l border-border")}
            >
              <div className="text-xs font-semibold text-muted-foreground">
                {renderMetricLabel(metric.label, metric.key)}
              </div>
              <div className="mt-2 text-base font-semibold text-foreground">
                {typeof metric.value === "number"
                  ? metric.value.toLocaleString("en-US")
                  : metric.value}
              </div>
              <div className="text-xs text-muted-foreground">
                {metric.detail}
              </div>
            </div>
          ))}
        </div>
      </div>
      <div className="sr-only"><table>
        <caption>
          Summary totals for staged, awaiting validation, complete, and not
          paginated agreements, plus metadata coverage and taxonomy coverage.
        </caption>
        <thead>
          <tr>
            <th scope="col">Metric</th>
            <th scope="col">Value</th>
            <th scope="col">Detail</th>
          </tr>
        </thead>
        <tbody>
          {stagedSummaryMetrics.map((metric) => (
            <tr key={`staged-summary-${metric.key}`}>
              <th scope="row">{metric.label}</th>
              <td>
                {typeof metric.value === "number"
                  ? metric.value.toLocaleString("en-US")
                  : metric.value}
              </td>
              <td>{metric.detail}</td>
            </tr>
          ))}
        </tbody>
      </table></div>
    </div>
  );

  const renderDealTypeSummaryTable = (className?: string) => (
    <div className={className}>
      <div className="grid gap-2 sm:hidden">
        {dealTypeTotals.metrics.map((metric) => (
          <dl
            key={metric.key}
            className="rounded-lg border border-border p-3"
          >
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              {metric.label}
            </dt>
            <dd className="mt-1 text-base font-semibold text-foreground">
              {metric.value.toLocaleString("en-US")}
            </dd>
            <dd className="text-xs text-muted-foreground">
              {metric.pct.toFixed(1)}% of total
            </dd>
          </dl>
        ))}
      </div>
      <div className="hidden overflow-x-auto rounded-lg border border-border sm:block">
        <Table className="min-w-[520px]">
          <caption className="sr-only">
            Deal counts by deal type across all filing years.
          </caption>
          <TableHeader>
            <TableRow>
              {dealTypeTotals.metrics.map((metric) => (
                <TableHead
                  key={metric.key}
                  scope="col"
                  className="text-xs uppercase tracking-wide text-muted-foreground"
                >
                  {metric.label}
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            <TableRow>
              {dealTypeTotals.metrics.map((metric) => (
                <TableCell key={metric.key} className="align-top">
                  <div className="text-base font-semibold text-foreground">
                    {metric.value.toLocaleString("en-US")}
                  </div>
                  <div className="text-xs font-mono tabular-nums text-muted-foreground">
                    {metric.pct.toFixed(1)}% of total
                  </div>
                </TableCell>
              ))}
            </TableRow>
          </TableBody>
        </Table>
      </div>
    </div>
  );

  const renderDealTypeChart = (className?: string) => (
    <Suspense
      fallback={<Skeleton className={CHART_HEIGHT_CLASS} />}
    >
      <DealTypesChart
        className={className}
        data={dealTypeChartData}
        describedBy={dealTypeChartDescriptionId}
        isMobile={isMobile}
        mode={dealTypeChartMode}
        series={dealTypeSeries}
        showSourceSplit={showDealTypeSourceSplit}
        tableId={dealTypeChartTableId}
        yearRange={dealTypeYearRange}
        yearTicks={dealTypeYearTicks}
      />
    </Suspense>
  );

  const renderStageFunnelTable = (className?: string) => (
    <div className={className}>
      <div className="grid gap-2 sm:hidden">
        {stageSummaryRows.map((row) => (
          <dl
            key={row.key}
            className="rounded-lg border border-border p-3"
          >
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              <StageLabel row={row} />
            </dt>
            <div className="mt-2 grid grid-cols-2 gap-3">
              <div>
                <dd className="text-xs uppercase tracking-wide text-muted-foreground">
                  Staged
                </dd>
                <dd className="text-base font-semibold text-foreground">
                  {row.staged.toLocaleString("en-US")}
                </dd>
              </div>
              <div>
                <dd className="text-xs uppercase tracking-wide text-muted-foreground">
                  Awaiting validation
                </dd>
                <dd className="text-base font-semibold text-foreground">
                  {row.awaiting.toLocaleString("en-US")}
                </dd>
              </div>
            </div>
          </dl>
        ))}
      </div>
      <div className="hidden overflow-x-auto rounded-lg border border-border sm:block">
        <Table className="min-w-[520px]">
          <caption className="sr-only">
            Staged agreements and agreements awaiting validation, by pipeline stage.
          </caption>
          <TableHeader>
            <TableRow>
              <TableHead
                scope="col"
                className="text-xs uppercase tracking-wide text-muted-foreground"
              >
                Stage
              </TableHead>
              <TableHead
                scope="col"
                className="text-xs uppercase tracking-wide text-muted-foreground"
              >
                Staged
              </TableHead>
              <TableHead
                scope="col"
                className="text-xs uppercase tracking-wide text-muted-foreground"
              >
                Awaiting validation
              </TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {stageSummaryRows.map((row) => (
              <TableRow key={row.key}>
                <TableCell className="font-medium text-foreground">
                  <StageLabel row={row} />
                </TableCell>
                <TableCell className="font-mono tabular-nums text-foreground">
                  {row.staged.toLocaleString("en-US")}
                </TableCell>
                <TableCell className="font-mono tabular-nums text-foreground">
                  {row.awaiting.toLocaleString("en-US")}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </div>
  );

  const panelSkeleton = (
    <div className="space-y-4" aria-hidden="true">
      <Skeleton className="h-[88px] w-full" />
      <Skeleton className={CHART_HEIGHT_CLASS} />
    </div>
  );

  // Footnotes and chart controls describe a drawn chart, so they wait for one.
  const stagedChartShown =
    !statusSummaryLoading && !statusSummaryError && stagedChartData.length > 0;
  const dealTypeChartShown =
    !dealTypeSummaryLoading &&
    dealTypeSummaryLoaded &&
    !dealTypeSummaryError &&
    dealTypeChartData.length > 0 &&
    dealTypeSeries.length > 0;

  return (
    <div className="space-y-6">
      <ChartPanel
        id={stagedTitleId}
        title="Processing status"
        description={
          <span id={stagedChartDescriptionId} className="prose-copy">
            Every ingested agreement by pipeline stage and filing year. Staged
            agreements have not finished processing. Agreements awaiting
            validation failed one of our automated checks or have not been
            checked yet. Search results and the API&apos;s{" "}
            <span className="font-mono text-foreground">/v1/sections/*</span> and{" "}
            <span className="font-mono text-foreground">/v1/agreements/*</span>{" "}
            routes include an agreement only when its latest XML has passed
            validation.
          </span>
        }
        footnote={
          stagedChartShown
            ? "The dashed divider marks the 2020/2021 boundary: from 2000 through 2020 the data comes from the DMA Corpus; from 2021 we source it from EDGAR."
            : undefined
        }
        mobileExpand={stagedChartData.length > 0 ? () => renderStagedChart() : false}
      >
        {statusSummaryLoading ? (
          panelSkeleton
        ) : statusSummaryError ? (
          <ErrorState
            error={statusSummaryQuery.apiError ?? statusSummaryError}
            onRetry={() => void statusSummaryQuery.refetch()}
            variant="inline"
          />
        ) : stagedChartData.length === 0 ? (
          <EmptyState title="No processing status data yet." variant="inline" />
        ) : (
          <div className="flex flex-col gap-4">
            {/* flex + gap, not space-y: the last child is an sr-only table, and
              Tailwind 4's space-y would add a gap after the visible content. */}
            {renderStagedSummaryTable()}
            {renderStagedChart()}
            {renderStageFunnelTable()}
            <div className="sr-only"><table id={stagedChartTableId}>
              <caption>
                Complete, awaiting validation, staged, and not paginated
                agreements by filing year
              </caption>
              <thead>
                <tr>
                  <th scope="col">Year</th>
                  <th scope="col">Complete</th>
                  <th scope="col">Awaiting validation</th>
                  <th scope="col">Staged</th>
                  <th scope="col">Not paginated</th>
                  <th scope="col">Total</th>
                </tr>
              </thead>
              <tbody>
                {stagedChartData.map((row) => (
                  <tr key={`staged-row-${row.year}`}>
                    <th scope="row">{row.year}</th>
                    <td>{row.processed.toLocaleString("en-US")}</td>
                    <td>{row.awaiting.toLocaleString("en-US")}</td>
                    <td>{row.staged.toLocaleString("en-US")}</td>
                    <td>{row.notPaginated.toLocaleString("en-US")}</td>
                    <td>
                      {(
                        row.processed +
                        row.awaiting +
                        row.staged +
                        row.notPaginated
                      ).toLocaleString("en-US")}
                    </td>
                  </tr>
                ))}
                <tr>
                  <th scope="row">Total</th>
                  <td>{stagedTotals.processed.toLocaleString("en-US")}</td>
                  <td>{stagedTotals.awaiting.toLocaleString("en-US")}</td>
                  <td>{stagedTotals.staged.toLocaleString("en-US")}</td>
                  <td>{stagedTotals.notPaginated.toLocaleString("en-US")}</td>
                  <td>{stagedTotals.total.toLocaleString("en-US")}</td>
                </tr>
              </tbody>
            </table></div>
          </div>
        )}
      </ChartPanel>

      <div ref={dealTypesPanelRef}>
        <ChartPanel
          id={dealTypeTitleId}
          title="Deal types"
          description={
            <span id={dealTypeChartDescriptionId} className="prose-copy">
              Processed agreements by deal type and filing year.
            </span>
          }
          controls={
            dealTypeChartShown ? (
            <SegmentedControl<DealTypeChartMode>
              value={dealTypeChartMode}
              onValueChange={setDealTypeChartMode}
              options={DEAL_TYPE_MODE_OPTIONS}
              aria-label="Deal type chart mode"
              size="sm"
            />
            ) : undefined
          }
          footnote={
            dealTypeChartShown
              ? "The dashed divider marks the 2020/2021 boundary between DMA Corpus and EDGAR-sourced data."
              : undefined
          }
          mobileExpand={
            dealTypeChartData.length > 0 && dealTypeSeries.length > 0
              ? () => renderDealTypeChart()
              : false
          }
        >
          {dealTypeSummaryLoading ||
          (!dealTypeSummaryLoaded && !dealTypeSummaryError) ? (
            panelSkeleton
          ) : dealTypeSummaryError ? (
            <ErrorState
              error={dealTypeSummaryQuery.apiError ?? dealTypeSummaryError}
              onRetry={() => void dealTypeSummaryQuery.refetch()}
              variant="inline"
            />
          ) : dealTypeChartData.length === 0 || dealTypeSeries.length === 0 ? (
            <EmptyState title="No deal type data yet." variant="inline" />
          ) : (
            <div className="flex flex-col gap-4">
              {/* flex + gap, not space-y: see the staged section above. */}
              {renderDealTypeSummaryTable()}
              {renderDealTypeChart()}
              <div className="sr-only"><table id={dealTypeChartTableId}>
                <caption>Deal type counts by filing year</caption>
                <thead>
                  <tr>
                    <th scope="col">Year</th>
                    {dealTypeSeries.map((series) => (
                      <th key={`deal-type-head-${series.key}`} scope="col">
                        {series.label}
                      </th>
                    ))}
                    <th scope="col">Total</th>
                  </tr>
                </thead>
                <tbody>
                  {dealTypeChartData.map((row) => {
                    const rowTotal = dealTypeSeries.reduce(
                      (sum, series) => sum + Number(row[series.key] ?? 0),
                      0,
                    );
                    return (
                      <tr key={`deal-type-row-${row.year}`}>
                        <th scope="row">{row.year}</th>
                        {dealTypeSeries.map((series) => (
                          <td key={`deal-type-cell-${row.year}-${series.key}`}>
                            {Number(row[series.key] ?? 0).toLocaleString("en-US")}
                          </td>
                        ))}
                        <td>{rowTotal.toLocaleString("en-US")}</td>
                      </tr>
                    );
                  })}
                  <tr>
                    <th scope="row">Total</th>
                    {dealTypeSeries.map((series) => (
                      <td key={`deal-type-total-${series.key}`}>
                        {series.total.toLocaleString("en-US")}
                      </td>
                    ))}
                    <td>{dealTypeTotals.total.toLocaleString("en-US")}</td>
                  </tr>
                </tbody>
              </table></div>
            </div>
          )}
        </ChartPanel>
      </div>
    </div>
  );
}
