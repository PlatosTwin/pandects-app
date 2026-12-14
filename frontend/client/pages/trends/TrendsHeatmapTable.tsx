import { Eyebrow } from "@/components/ui/eyebrow";
import { heatmapCellFill } from "@/lib/chart-palette";
import { cn } from "@/lib/utils";
import type { TrendsHeatmapCell } from "./trends-data";

// The segment column stays put while the cells scroll sideways, so each row
// keeps its label on narrow screens.
// Narrow on phones (labels wrap) so a full data cell still fits beside it.
const STICKY_SEGMENT_CELL =
  "sticky left-0 z-10 w-24 bg-background px-2 text-left text-foreground shadow-[1px_0_0_hsl(var(--foreground)/0.12)] sm:w-64 sm:px-3";
const SEGMENT_LABEL = "block wrap-break-word sm:overflow-hidden sm:text-ellipsis sm:whitespace-nowrap";

export function TrendsHeatmapTable({
  caption,
  className,
  columns,
  formatterLabel,
  getCell,
  rows,
}: {
  caption: string;
  className?: string;
  columns: string[];
  formatterLabel: string;
  getCell: (row: string, column: string) => TrendsHeatmapCell;
  rows: string[];
}) {
  return (
    <div className={cn("overflow-x-auto rounded-lg border border-border bg-background/80", className)}>
      <table className="w-full min-w-160 table-fixed border-collapse text-sm sm:min-w-4xl">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr className="border-b border-border">
            <th className={cn(STICKY_SEGMENT_CELL, "py-2 font-semibold")}>
              Segment
            </th>
            {columns.map((column) => (
              <th
                key={column}
                className="w-44 px-3 py-2 text-center font-semibold text-foreground"
                title={column}
              >
                <span className="block overflow-hidden text-ellipsis whitespace-nowrap">
                  {column}
                </span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row} className="border-b border-border/50 last:border-0">
              <th className={cn(STICKY_SEGMENT_CELL, "py-3 font-medium")} title={row}>
                <span className={SEGMENT_LABEL}>
                  {row}
                </span>
              </th>
              {columns.map((column) => {
                const cell = getCell(row, column);
                const opacity = 0.1 + (cell.intensity * 0.75);
                const backgroundColor = heatmapCellFill(opacity);
                // text-foreground clears WCAG AA against the blue fill at every
                // intensity in both themes; white-on-blue fails in light mode.
                const foregroundClass = "text-foreground";

                return (
                  <td key={`${row}-${column}`} className="w-44 px-2 py-2 align-top">
                    <div
                      className={cn(
                        "flex min-h-27 w-full flex-col items-center justify-center rounded-md border border-border/50 px-3 py-3 text-center shadow-raised transition-colors",
                        foregroundClass,
                      )}
                      style={
                        cell.rawValue === null || cell.rawValue === 0
                          ? undefined
                          : { backgroundColor }
                      }
                      aria-label={`${row}, ${column}, ${formatterLabel}: ${cell.displayValue}`}
                    >
                      <Eyebrow className="text-current">{formatterLabel}</Eyebrow>
                      <div className="mt-1 font-mono text-sm tabular-nums">
                        {cell.displayValue}
                      </div>
                    </div>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
