import type { ReactNode } from "react";

import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { cn } from "@/lib/utils";

export const formatEvalMetric = (value: number) => `${(value * 100).toFixed(2)}%`;

/** Badge pill shown next to a model title (e.g. "Binary classifier"). */
export function EvalBadge({ children }: { children: ReactNode }) {
  return (
    <Badge
      variant="chip"
      className="font-mono font-normal text-muted-foreground"
    >
      {children}
    </Badge>
  );
}

/** Title + badge header row used in model cards and accordion triggers. */
export function EvalModelHeader({
  badge,
  className,
  title,
}: {
  badge: string;
  className?: string;
  title: string;
}) {
  return (
    <div
      className={cn(
        "flex flex-wrap items-center justify-between gap-3",
        className,
      )}
    >
      <div className="text-sm font-semibold text-foreground">{title}</div>
      <EvalBadge>{badge}</EvalBadge>
    </div>
  );
}

/** Card wrapper for a model's metrics: header row plus content. */
export function EvalModelCard({
  badge,
  children,
  contentClassName = "mt-4",
  title,
}: {
  badge: string;
  children: ReactNode;
  contentClassName?: string;
  title: string;
}) {
  return (
    <Card className="rounded-2xl border border-border bg-card/60 shadow-raised p-6">
      <EvalModelHeader badge={badge} title={title} />
      <div className={contentClassName}>{children}</div>
    </Card>
  );
}

/**
 * Bordered metrics panel. With `right` set, the title renders in a header row
 * with the extra element (children then need no top margin); without it, the
 * title stands alone and children carry their own `mt-3` spacing.
 */
export function EvalPanel({
  children,
  right,
  title,
}: {
  children: ReactNode;
  right?: ReactNode;
  title: string;
}) {
  const titleElement = (
    <div className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
      {title}
    </div>
  );
  return (
    <div className="min-w-0 rounded-xl border border-border bg-background/60 p-4">
      {right ? (
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          {titleElement}
          {right}
        </div>
      ) : (
        titleElement
      )}
      {children}
    </div>
  );
}

/** Single summary metric tile (label over large value). */
export function EvalSummaryTile({
  label,
  muted = false,
  value,
}: {
  label: string;
  muted?: boolean;
  value: string;
}) {
  return (
    <div className="text-center sm:text-left">
      <div
        className={cn(
          "text-[11px] font-semibold uppercase tracking-wide",
          muted
            ? "text-muted-foreground"
            : "text-success",
        )}
      >
        {label}
      </div>
      <div className="mt-1 text-2xl font-semibold text-foreground">{value}</div>
    </div>
  );
}

/** Success-tinted summary strip holding a grid of EvalSummaryTiles. */
export function EvalSummaryGrid({
  columnsClassName,
  metrics,
}: {
  columnsClassName: string;
  metrics: Array<{ label: string; value: string }>;
}) {
  return (
    <div className="rounded-lg bg-success/8 p-3 lg:col-span-2">
      <div
        className={cn(
          "grid gap-3 text-foreground",
          columnsClassName,
        )}
      >
        {metrics.map((metric) => (
          <EvalSummaryTile
            key={metric.label}
            label={metric.label}
            value={metric.value}
          />
        ))}
      </div>
    </div>
  );
}

/** Box around a wide table. It takes focus, so that the arrow keys can scroll it. */
export function TableScrollBox({
  children,
  className,
  label,
}: {
  children: ReactNode;
  className?: string;
  label: string;
}) {
  return (
    <div
      role="region"
      aria-label={label}
      tabIndex={0}
      className={cn(
        "w-full overflow-x-auto focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring",
        className,
      )}
    >
      {children}
    </div>
  );
}

/** Confusion matrix panel; `labels` name both axes in matrix order. */
export function ConfusionMatrixPanel({
  caption,
  labels,
  matrix,
  minTableWidthClass,
}: {
  caption: string;
  labels: string[];
  matrix: number[][];
  minTableWidthClass: string;
}) {
  return (
    <EvalPanel title="Confusion matrix">
      <div className="mt-3 space-y-2">
        <div className="text-center text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
          Predicted
        </div>
        <TableScrollBox label={caption} className="max-w-full">
          <div className="flex items-stretch gap-0">
            <div className="relative w-0">
              <span className="absolute right-1 top-1/2 -translate-y-1/2 -rotate-90 text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
                Actual
              </span>
            </div>
            <table
              className={cn(
                "w-full table-fixed border-separate border-spacing-1 text-[11px]",
                minTableWidthClass,
              )}
            >
              <colgroup>
                <col className="w-8" />
                {labels.map((label) => (
                  <col key={label} className="w-12" />
                ))}
              </colgroup>
              <caption className="sr-only">{caption}</caption>
              <thead>
                <tr>
                  <th
                    aria-hidden="true"
                    className="p-1 text-left text-muted-foreground"
                  />
                  {labels.map((label) => (
                    <th
                      key={label}
                      scope="col"
                      className="p-1 text-center font-mono text-muted-foreground"
                    >
                      {label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {matrix.map((row, rowIndex) => {
                  const rowTotal = row.reduce((sum, cell) => sum + cell, 0);
                  return (
                  <tr key={labels[rowIndex]}>
                    <th
                      scope="row"
                      className="p-1 pl-0 text-left font-mono text-muted-foreground"
                    >
                      {labels[rowIndex]}
                    </th>
                    {row.map((value, colIndex) => {
                      const isDiagonal = rowIndex === colIndex;
                      const hasValue = value > 0;
                      // Alpha scales with the cell's share of its row, so a
                      // single stray error reads lighter than a systematic one.
                      const share = rowTotal > 0 ? value / rowTotal : 0;
                      const alpha = (0.08 + 0.42 * share).toFixed(3);
                      const cellStyle = hasValue
                        ? {
                            backgroundColor: isDiagonal
                              ? `hsl(var(--success) / ${alpha})`
                              : `hsl(var(--destructive) / ${alpha})`,
                          }
                        : undefined;
                      const cellClass = hasValue
                        ? "text-foreground"
                        : "bg-muted/40 text-muted-foreground/60";
                      return (
                        <td
                          key={`${rowIndex}-${colIndex}`}
                          className={`rounded-md px-2 py-1 text-center font-mono ${cellClass}`}
                          style={cellStyle}
                        >
                          {value}
                        </td>
                      );
                    })}
                  </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </TableScrollBox>
      </div>
    </EvalPanel>
  );
}

export function PerClassMetricsPanel({
  caption,
  labels,
  matrix,
}: {
  caption: string;
  labels: string[];
  matrix: number[][];
}) {
  return (
    <EvalPanel title="Per-class metrics">
      <TableScrollBox label={caption} className="mt-3">
        <table className="w-full min-w-[320px] text-xs">
          <caption className="sr-only">{caption}</caption>
          <thead>
            <tr className="border-b border-border text-left text-[11px] uppercase tracking-wide text-muted-foreground">
              <th scope="col" className="pb-2 pr-3">
                Class
              </th>
              <th scope="col" className="pb-2 pr-3 text-right">
                Actual
              </th>
              <th scope="col" className="pb-2 pr-3 text-right">
                Precision
              </th>
              <th scope="col" className="pb-2 pr-3 text-right">
                Recall
              </th>
              <th scope="col" className="pb-2 text-right">
                F1
              </th>
            </tr>
          </thead>
          <tbody className="font-mono text-muted-foreground">
            {matrix.map((row, index) => {
              const actual = row.reduce((sum, count) => sum + count, 0);
              const predicted = matrix.reduce((sum, counts) => sum + counts[index], 0);
              const correct = row[index];
              const f1 = actual || predicted ? (2 * correct) / (actual + predicted) : null;
              const statusClass =
                f1 !== null && f1 >= 0.95
                  ? "bg-success"
                  : f1 !== null && f1 < 0.9
                    ? "bg-warning"
                    : "bg-muted-foreground/40";
              return (
                <tr key={labels[index]} className="border-b border-border/50">
                  <th
                    scope="row"
                    className="py-2 pr-3 text-left text-foreground font-normal"
                  >
                    <span
                      className={`mr-2 inline-flex h-2 w-2 rounded-full ${statusClass}`}
                    />
                    {labels[index]}
                  </th>
                  <td className="py-2 pr-3 text-right">
                    {actual.toLocaleString("en-US")}
                  </td>
                  <td className="py-2 pr-3 text-right">
                    {predicted ? formatEvalMetric(correct / predicted) : "—"}
                  </td>
                  <td className="py-2 pr-3 text-right">
                    {actual ? formatEvalMetric(correct / actual) : "—"}
                  </td>
                  <td className="py-2 text-right">{f1 === null ? "—" : formatEvalMetric(f1)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </TableScrollBox>
    </EvalPanel>
  );
}
