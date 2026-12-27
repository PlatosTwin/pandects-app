import { heatmapCellFill } from "@/lib/chart-palette";
import { cn } from "@/lib/utils";
import type { TrendsHeatmapCell } from "./trends-data";

// The segment column stays put while the cells scroll sideways, so each row
// keeps its label on narrow screens.
// Narrow on phones (labels wrap) so a full data cell still fits beside it.
const STICKY_SEGMENT_CELL =
  "sticky left-0 z-10 w-24 bg-background pr-2 text-left text-foreground shadow-[1px_0_0_hsl(var(--border))] sm:w-44 sm:pr-3";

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
    <div className={cn("overflow-x-auto border-y", className)}>
      <table className="w-full table-fixed border-collapse text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr className="border-b border-border">
            <th scope="col" className={cn(STICKY_SEGMENT_CELL, "py-2 font-medium")}>
              Segment
              <span className="block text-xs text-muted-foreground">{formatterLabel}</span>
            </th>
            {columns.map((column) => (
              <th
                key={column}
                scope="col"
                className="w-32 px-2 py-2 text-center font-medium [overflow-wrap:anywhere]"
                title={column}
              >
                {column}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row} className="border-b last:border-0">
              <th scope="row" className={cn(STICKY_SEGMENT_CELL, "py-3 font-medium [overflow-wrap:anywhere]")} title={row}>
                {row}
              </th>
              {columns.map((column) => {
                const cell = getCell(row, column);
                const opacity = 0.1 + (cell.intensity * 0.75);
                const backgroundColor = heatmapCellFill(opacity);
                // text-foreground clears WCAG AA against the blue fill at every
                // intensity in both themes; white-on-blue fails in light mode.
                return (
                  <td key={`${row}-${column}`} className="p-1">
                    <div
                      className="flex min-h-14 items-center justify-center rounded-sm px-2 py-3 text-center font-medium tabular-nums text-foreground"
                      style={
                        cell.rawValue === null || cell.rawValue === 0
                          ? undefined
                          : { backgroundColor }
                      }
                      aria-label={`${row}, ${column}, ${formatterLabel}: ${cell.displayValue}`}
                    >
                      {cell.displayValue}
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
