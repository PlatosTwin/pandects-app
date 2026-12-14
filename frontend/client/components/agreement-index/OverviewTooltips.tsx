import type { ReactNode } from "react";
import { AdaptiveTooltip } from "@/components/ui/adaptive-tooltip";
import type { MetadataFieldCoverageRow } from "@shared/insights";
import type { StageSummaryRow } from "@/lib/agreement-index-overview";
import { formatNumberValue } from "@/lib/format-utils";

const STAGE_TOOLTIP_COPY = {
  "0_staging":
    "Agreements awaiting pre-processing (splitting into pages, classifying, etc.).",
  "1_pre_processing":
    "Agreements that have been pre-processed and are awaiting tagging by our named-entity recognition (NER) model.",
  "2_tagging":
    "Agreements that have been tagged and are awaiting compilation into XML. The tags are checked when the XML is checked.",
  "3_xml":
    "Agreements that have been compiled into XML and are awaiting verification (via AI or manually, if that fails) before their sections are stored.",
} as const;

/** The green bucket of the status summary (`color = 'green'` in the ETL). */
const COMPLETE_STAGE_TOOLTIP =
  "Passed every pipeline stage: verified XML, sections stored, and no tags changed since the XML was built.";

const formatCoverageRatio = (
  covered: number,
  eligible: number,
  label: string,
) =>
  `${formatNumberValue(covered, { maximumFractionDigits: 0 })} / ${formatNumberValue(
    eligible,
    {
      maximumFractionDigits: 0,
    },
  )} ${label}`;

const formatCoveragePct = (pct: number | null) =>
  pct === null ? "—" : `${pct.toFixed(1)}%`;

function MetadataFieldCoverageTooltip({
  statusSummaryMetadataFieldCoverage,
}: {
  statusSummaryMetadataFieldCoverage: MetadataFieldCoverageRow[];
}) {
  return (
    <div className="space-y-3">
      <div className="space-y-1">
        <p className="text-xs font-medium text-foreground">Coverage by field</p>
        <p className="text-xs prose-copy">
          Price fields count only deals they apply to; for example, cash price
          counts only cash or mixed deals.
        </p>
      </div>
      <div className="space-y-2">
        {statusSummaryMetadataFieldCoverage.length === 0 ? (
          <p className="text-xs text-muted-foreground">
            Field-level coverage is unavailable.
          </p>
        ) : (
          statusSummaryMetadataFieldCoverage.map((row) => (
            <div
              key={row.field}
              className="rounded-md border border-border bg-background/70 p-2"
            >
              <div className="text-xs font-medium text-foreground">
                {row.label}
              </div>
              <div className="mt-1 grid grid-cols-[minmax(0,1fr)_auto] items-start gap-x-3 gap-y-1 text-[11px] text-muted-foreground">
                <div className="min-w-0">
                  {formatCoverageRatio(
                    row.processed_covered_agreements,
                    row.processed_eligible_agreements,
                    "processed deals",
                  )}
                </div>
                <div className="text-right font-mono tabular-nums">
                  {formatCoveragePct(row.processed_coverage_pct)}
                </div>
                <div className="min-w-0">
                  {formatCoverageRatio(
                    row.ingested_covered_agreements,
                    row.ingested_eligible_agreements,
                    "ingested deals",
                  )}
                </div>
                <div className="text-right font-mono tabular-nums">
                  {formatCoveragePct(row.ingested_coverage_pct)}
                </div>
              </div>
              {row.note ? (
                <div className="mt-1 text-[11px] leading-relaxed prose-copy">
                  {row.note}
                </div>
              ) : null}
            </div>
          ))
        )}
      </div>
    </div>
  );
}

function AwaitingValidationTooltip({
  xmlAwaitingValidationPct,
}: {
  xmlAwaitingValidationPct: number | null;
}) {
  return (
    <div className="space-y-3">
      <p className="text-xs leading-relaxed prose-copy">
        The vast majority of agreements awaiting validation are awaiting{" "}
        <em>XML validation</em>, which happens when they fail either our hard
        validation rules or are rejected by the LLM validator.
      </p>
      <p className="text-xs leading-relaxed prose-copy">
        Not all agreements that fail validation are invalid, however. We&apos;ve
        found that a non-negligible number of agreements awaiting XML validation
        accurately represent the original agreement, and it is the original
        agreement that fails validation.
      </p>
      <p className="text-xs leading-relaxed prose-copy">
        For instance,{" "}
        <a
          href="https://www.sec.gov/Archives/edgar/data/862861/000095017023013095/jan-ex10_95.htm"
          target="_blank"
          rel="noreferrer"
          className="text-foreground underline underline-offset-2"
        >
          this agreement
        </a>{" "}
        progresses straight from 4.10 to 4.12.{" "}
        <a
          href="https://www.sec.gov/Archives/edgar/data/1863181/000114036123012443/ny20008306x2_ex2-1.htm"
          target="_blank"
          rel="noreferrer"
          className="text-foreground underline underline-offset-2"
        >
          This one
        </a>{" "}
        has two sections labeled 12.1.{" "}
        <a
          href="https://www.sec.gov/Archives/edgar/data/1078799/000107997321000583/ex2x1.htm"
          target="_blank"
          rel="noreferrer"
          className="text-foreground underline underline-offset-2"
        >
          This one
        </a>{" "}
        skips straight from 4.12 to 4.14. And{" "}
        <a
          href="https://www.sec.gov/Archives/edgar/data/1820143/000119312521053301/d102219dex21.htm"
          target="_blank"
          rel="noreferrer"
          className="text-foreground underline underline-offset-2"
        >
          this one
        </a>{" "}
        skips straight from 8.07 to 8.09.
      </p>
      <p className="text-xs leading-relaxed prose-copy">
        We have implemented several measures to keep such agreements from being
        screened out, and are slowly running invalid agreements through this new
        system. In the meantime, only{" "}
        <span className="font-mono tabular-nums text-foreground">
          {xmlAwaitingValidationPct === null
            ? "—"
            : `${xmlAwaitingValidationPct.toFixed(1)}%`}
        </span>{" "}
        of ingested agreements are awaiting XML validation.
      </p>
    </div>
  );
}

/** A summary-tile label, with a help tooltip for the tiles that have one. */
export function OverviewMetricLabel({
  label,
  metricKey,
  statusSummaryMetadataFieldCoverage,
  xmlAwaitingValidationPct,
}: {
  label: string;
  metricKey: string;
  statusSummaryMetadataFieldCoverage: MetadataFieldCoverageRow[];
  xmlAwaitingValidationPct: number | null;
}): ReactNode {
  if (metricKey === "processed") {
    return (
      <span className="inline-flex items-center gap-1">
        <span>{label}</span>
        <AdaptiveTooltip
          trigger={
            <button
              type="button"
              aria-label="Complete details"
              className="tooltip-help-trigger-compact min-h-[24px] min-w-[24px] sm:min-h-4 sm:min-w-4"
            >
              ?
            </button>
          }
          content={COMPLETE_STAGE_TOOLTIP}
          tooltipProps={{ side: "top", align: "start", className: "max-w-[320px] text-xs" }}
          popoverProps={{
            side: "top",
            align: "start",
            className: "w-[min(20rem,calc(100vw-2rem))] p-3 text-xs",
          }}
          delayDuration={0}
        />
      </span>
    );
  }
  if (metricKey === "metadata-coverage") {
    return (
      <span className="inline-flex items-center gap-1">
        <span>{label}</span>
        <AdaptiveTooltip
          trigger={
            <button
              type="button"
              aria-label="Metadata coverage details by field"
              className="tooltip-help-trigger-compact min-h-[24px] min-w-[24px] sm:min-h-4 sm:min-w-4"
            >
              ?
            </button>
          }
          content={
            <MetadataFieldCoverageTooltip
              statusSummaryMetadataFieldCoverage={statusSummaryMetadataFieldCoverage}
            />
          }
          tooltipProps={{
            side: "top",
            align: "start",
            className:
              "max-h-[min(28rem,calc(100vh-6rem))] max-w-[340px] overflow-y-auto text-xs",
          }}
          popoverProps={{
            side: "top",
            align: "start",
            className:
              "max-h-[min(28rem,calc(100vh-6rem))] w-[min(22rem,calc(100vw-2rem))] max-w-88 overflow-y-auto p-3 text-xs",
          }}
          delayDuration={0}
        />
      </span>
    );
  }
  if (metricKey === "awaiting") {
    return (
      <span className="inline-flex items-center gap-1">
        <span>{label}</span>
        <AdaptiveTooltip
          trigger={
            <button
              type="button"
              aria-label="Awaiting validation details"
              className="tooltip-help-trigger-compact min-h-[24px] min-w-[24px] sm:min-h-4 sm:min-w-4"
            >
              ?
            </button>
          }
          content={
            <AwaitingValidationTooltip xmlAwaitingValidationPct={xmlAwaitingValidationPct} />
          }
          tooltipProps={{
            side: "top",
            align: "start",
            className:
              "max-h-[min(28rem,calc(100vh-6rem))] max-w-[360px] overflow-y-auto text-xs",
          }}
          popoverProps={{
            side: "top",
            align: "start",
            className:
              "max-h-[min(28rem,calc(100vh-6rem))] w-[min(24rem,calc(100vw-2rem))] max-w-[24rem] overflow-y-auto p-3 text-xs",
          }}
          delayDuration={0}
        />
      </span>
    );
  }
  return label;
}

/** A pipeline-stage label with its help tooltip. */
export function StageLabel({ row }: { row: StageSummaryRow }) {
  return (
    <span className="inline-flex items-center gap-1">
      <span>{row.label}</span>
      <AdaptiveTooltip
        trigger={
          <button
            type="button"
            aria-label={`${row.label} stage details`}
            className="tooltip-help-trigger-compact min-h-[24px] min-w-[24px] sm:min-h-4 sm:min-w-4"
          >
            ?
          </button>
        }
        content={<p>{STAGE_TOOLTIP_COPY[row.key]}</p>}
        tooltipProps={{
          side: "top",
          className: "max-w-[260px] text-xs",
        }}
        popoverProps={{
          side: "top",
          className: "w-auto max-w-[260px] p-2 text-xs",
        }}
        delayDuration={0}
      />
    </span>
  );
}
