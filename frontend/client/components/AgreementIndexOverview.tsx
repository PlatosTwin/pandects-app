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
  AgreementDealTypeSummaryResponse,
  AgreementDealTypeYearRow,
  AgreementStatusSummaryResponse,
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
import { spansSourceSplit } from "@/lib/chart-palette";
import { formatCount, formatPercent } from "@/lib/format-utils";
import { cn } from "@/lib/utils";
import { buildYearAxisGuides } from "@/lib/year-axis";
import { useIsMobile } from "@/hooks/use-mobile";
import { useHydrated } from "@/hooks/use-hydrated";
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

export function AgreementIndexOverview({ initialStatus, initialDealTypes }: {
  initialStatus?: AgreementStatusSummaryResponse;
  initialDealTypes?: AgreementDealTypeSummaryResponse;
}) {
  const hydrated = useHydrated();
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
  const statusSummaryData = statusSummaryQuery.data ?? (statusSummaryQuery.isLoading ? initialStatus : undefined);
  const statusSummary = statusSummaryData?.years ?? EMPTY_STATUS_ROWS;
  const statusSummaryLoading = statusSummaryQuery.isLoading && !statusSummaryData;
  const statusSummaryError = statusSummaryQuery.error;
  const statusSummaryMetadataCoveredAgreements =
    statusSummaryData?.metadata_covered_agreements ?? null;
  const statusSummaryMetadataCoveragePct = statusSummaryData?.metadata_coverage_pct ?? null;
  const statusSummaryMetadataFieldCoverage =
    statusSummaryData?.metadata_field_coverage ?? EMPTY_FIELD_COVERAGE;
  const statusSummaryTaxonomyCoveredSections =
    statusSummaryData?.taxonomy_covered_sections ?? null;
  const statusSummaryTaxonomyCoveragePct = statusSummaryData?.taxonomy_coverage_pct ?? null;

  const stagedChartData = useMemo(
    () => buildStagedChartData(statusSummary),
    [statusSummary],
  );
  const stagedTotals = useMemo(
    () => sumStagedTotals(stagedChartData),
    [stagedChartData],
  );
  // The public API can move to the next release while the static site is deploying.
  const refreshDeals = !!(initialStatus && initialDealTypes && statusSummaryQuery.data && (
    statusSummaryQuery.data.latest_filing_date !== initialStatus.latest_filing_date ||
    stagedTotals.processed !== initialDealTypes.years.reduce((sum, row) => sum + row.count, 0)
  ));
  const dealTypeSummaryQuery = useAgreementDealTypesSummary({ enabled: dealTypesPanelNear || refreshDeals });
  const dealTypeSummaryError = dealTypeSummaryQuery.error;
  const deals = dealTypeSummaryQuery.data ?? (dealTypeSummaryError || refreshDeals ? undefined : initialDealTypes);
  const dealTypeSummary = deals?.years ?? EMPTY_DEAL_TYPE_ROWS;
  const dealTypeSummaryLoading = dealTypeSummaryQuery.isLoading && !deals;
  const dealTypeSummaryLoaded = dealTypeSummaryQuery.isLoaded || !!deals;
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
  const showSourceSplit = spansSourceSplit(stagedYearRange);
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
  const showDealTypeSourceSplit = spansSourceSplit(dealTypeYearRange);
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

  const renderStagedChart = (className?: string) => !hydrated ? <Skeleton className={CHART_HEIGHT_CLASS} /> : (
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
      <div className="grid grid-cols-2 gap-x-4 border-y sm:hidden">
        {stagedSummaryMetrics.map((metric) => (
          <dl
            key={metric.key}
            className="min-w-0 py-3"
          >
            <dt className="text-xs font-medium text-muted-foreground">
              {renderMetricLabel(metric.label, metric.key)}
            </dt>
            <dd className="mt-1 text-lg font-[550] tracking-tight tabular-nums text-foreground">
              {typeof metric.value === "number"
                ? formatCount(metric.value)
                : metric.value}
            </dd>
            <dd className="text-xs text-muted-foreground">{metric.detail}</dd>
          </dl>
        ))}
      </div>
      <div className="hidden overflow-x-auto border-y sm:grid">
        <div className="grid min-w-[520px] grid-cols-4">
          {stagedPrimarySummaryMetrics.map((metric, index) => (
            <div
              key={metric.key}
              className={cn("py-3 pr-3", index > 0 && "border-l pl-4")}
            >
              <div className="text-xs font-medium text-muted-foreground">
                {renderMetricLabel(metric.label, metric.key)}
              </div>
              <div className="mt-2 text-lg font-[550] tracking-tight tabular-nums text-foreground">
                {typeof metric.value === "number"
                  ? formatCount(metric.value)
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
              className={cn("py-3 pr-3", index > 0 && "border-l pl-4")}
            >
              <div className="text-xs font-medium text-muted-foreground">
                {renderMetricLabel(metric.label, metric.key)}
              </div>
              <div className="mt-2 text-lg font-[550] tracking-tight tabular-nums text-foreground">
                {typeof metric.value === "number"
                  ? formatCount(metric.value)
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
                  ? formatCount(metric.value)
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
      <div className="grid grid-cols-2 gap-x-4 border-y sm:hidden">
        {dealTypeTotals.metrics.map((metric) => (
          <dl
            key={metric.key}
            className="min-w-0 py-3"
          >
            <dt className="text-xs font-medium text-muted-foreground">
              {metric.label}
            </dt>
            <dd className="mt-1 text-lg font-[550] tracking-tight tabular-nums text-foreground">
              {formatCount(metric.value)}
            </dd>
            <dd className="text-xs text-muted-foreground">
              {formatPercent(metric.pct)} of total
            </dd>
          </dl>
        ))}
      </div>
      <div className="hidden overflow-x-auto border-y sm:block">
        <Table className="min-w-[520px] [&_td]:py-3">
          <caption className="sr-only">
            Deal counts by deal type across all filing years.
          </caption>
          <TableHeader>
            <TableRow>
              {dealTypeTotals.metrics.map((metric) => (
                <TableHead
                  key={metric.key}
                  scope="col"
                  className="text-xs font-medium text-muted-foreground"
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
                  <div className="text-lg font-[550] tracking-tight tabular-nums text-foreground">
                    {formatCount(metric.value)}
                  </div>
                  <div className="text-xs tabular-nums text-muted-foreground">
                    {formatPercent(metric.pct)} of total
                  </div>
                </TableCell>
              ))}
            </TableRow>
          </TableBody>
        </Table>
      </div>
    </div>
  );

  const renderDealTypeChart = (className?: string) => !hydrated ? <Skeleton className={CHART_HEIGHT_CLASS} /> : (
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
      <div className="grid divide-y border-y sm:hidden">
        {stageSummaryRows.map((row) => (
          <div
            key={row.key}
            className="min-w-0 py-3"
          >
            <div className="text-xs font-medium text-muted-foreground">
              <StageLabel row={row} />
            </div>
            <dl aria-label={row.label} className="mt-2 grid grid-cols-2 gap-3">
              <div>
                <dt className="text-xs font-medium text-muted-foreground">
                  Staged
                </dt>
                <dd className="text-lg font-[550] tracking-tight tabular-nums text-foreground">
                  {formatCount(row.staged)}
                </dd>
              </div>
              <div>
                <dt className="text-xs font-medium text-muted-foreground">
                  Awaiting validation
                </dt>
                <dd className="text-lg font-[550] tracking-tight tabular-nums text-foreground">
                  {formatCount(row.awaiting)}
                </dd>
              </div>
            </dl>
          </div>
        ))}
      </div>
      <div className="hidden overflow-x-auto border-y sm:block">
        <Table className="min-w-[520px] [&_td]:py-3">
          <caption className="sr-only">
            Staged agreements and agreements awaiting validation, by pipeline stage.
          </caption>
          <TableHeader>
            <TableRow>
              <TableHead
                scope="col"
                className="text-xs font-medium text-muted-foreground"
              >
                Stage
              </TableHead>
              <TableHead
                scope="col"
                className="text-right text-xs font-medium text-muted-foreground"
              >
                Staged
              </TableHead>
              <TableHead
                scope="col"
                className="text-right text-xs font-medium text-muted-foreground"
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
                <TableCell className="text-right tabular-nums text-foreground">
                  {formatCount(row.staged)}
                </TableCell>
                <TableCell className="text-right tabular-nums text-foreground">
                  {formatCount(row.awaiting)}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </div>
  );

  const renderPanelSkeleton = (panel: "processing" | "deals") => (
    <div className="space-y-4" role="status">
      <span className="sr-only">{panel === "processing" ? "Loading processing status…" : "Loading deal types…"}</span>
      {panel === "processing" ? (
        <div className="grid grid-cols-2 gap-x-4 border-y sm:grid-cols-4">
          {stagedSummaryMetrics.map((metric, index) => (
            <div key={metric.key} className={cn("py-3", index >= stagedPrimarySummaryMetrics.length && "sm:col-span-2 sm:border-t")}>
              <Skeleton className="h-[24px] w-3/4 max-w-32 sm:h-4" />
              <Skeleton className="mt-1 h-7 w-1/2 max-w-24 sm:mt-2" />
              <Skeleton className="h-4 w-2/3 max-w-28" />
            </div>
          ))}
        </div>
      ) : (
        <Skeleton className="h-44 w-full sm:h-[118px]" />
      )}
      <Skeleton className={CHART_HEIGHT_CLASS} />
      {panel === "processing" && (
        <div className="divide-y border-y">
          <div className="hidden h-12 sm:block" />
          {stageSummaryRows.map(({ key }) => (
            <div className="flex h-24 items-center justify-between sm:h-12" key={key}>
              <Skeleton className="h-4 w-1/3" />
              <Skeleton className="h-4 w-1/6" />
              <Skeleton className="h-4 w-1/6" />
            </div>
          ))}
        </div>
      )}
      <Skeleton className="h-9 w-24 sm:hidden" />
      <Skeleton className="h-12 w-3/4 sm:h-4" />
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
    <div className="space-y-8">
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
          renderPanelSkeleton("processing")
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
                    <td>{formatCount(row.processed)}</td>
                    <td>{formatCount(row.awaiting)}</td>
                    <td>{formatCount(row.staged)}</td>
                    <td>{formatCount(row.notPaginated)}</td>
                    <td>
                      {formatCount(
                        row.processed +
                          row.awaiting +
                          row.staged +
                          row.notPaginated,
                      )}
                    </td>
                  </tr>
                ))}
                <tr>
                  <th scope="row">Total</th>
                  <td>{formatCount(stagedTotals.processed)}</td>
                  <td>{formatCount(stagedTotals.awaiting)}</td>
                  <td>{formatCount(stagedTotals.staged)}</td>
                  <td>{formatCount(stagedTotals.notPaginated)}</td>
                  <td>{formatCount(stagedTotals.total)}</td>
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
            renderPanelSkeleton("deals")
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
                            {formatCount(Number(row[series.key] ?? 0))}
                          </td>
                        ))}
                        <td>{formatCount(rowTotal)}</td>
                      </tr>
                    );
                  })}
                  <tr>
                    <th scope="row">Total</th>
                    {dealTypeSeries.map((series) => (
                      <td key={`deal-type-total-${series.key}`}>
                        {formatCount(series.total)}
                      </td>
                    ))}
                    <td>{formatCount(dealTypeTotals.total)}</td>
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
