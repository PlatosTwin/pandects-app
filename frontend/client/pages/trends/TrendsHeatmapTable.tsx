import { useId, useState } from "react";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { useMediaQuery } from "@/hooks/use-media-query";
import { heatmapCellFill } from "@/lib/chart-palette";
import { cn } from "@/lib/utils";
import type { TrendsHeatmapCell } from "./trends-data";

// The segment column stays put while the cells scroll sideways, so each row
// keeps its label on narrow screens.
// On phones a selector replaces the horizontal scroll.
const STICKY_SEGMENT_CELL =
  "sticky left-0 z-10 w-24 bg-background pr-2 text-left text-foreground shadow-[1px_0_0_hsl(var(--border))] sm:w-44 sm:pr-3";

export function TrendsHeatmapTable({
  caption,
  columnLabel,
  rowLabel,
  className,
  columns,
  formatterLabel,
  getCell,
  rows,
}: {
  caption: string;
  columnLabel: string;
  rowLabel: string;
  className?: string;
  columns: string[];
  formatterLabel: string;
  getCell: (row: string, column: string) => TrendsHeatmapCell;
  rows: string[];
}) {
  const narrow = useMediaQuery(columns.length > 3 ? "(max-width: 900px)" : "(max-width: 639px)");
  const [selected, setSelected] = useState("");
  const labelId = useId();
  // Switching metrics can change which industries are in the top five.
  const current = columns.includes(selected) ? selected : columns[0];
  const compact = narrow && columns.length > 0;
  const hasSelector = compact && columns.length > 1;
  const visibleColumns = compact ? [current] : columns;
  const showColumnGroup = !hasSelector && visibleColumns.length > 0;

  return (
    <>
      {hasSelector && (
        <div className="mb-4 grid gap-1.5">
          <span id={labelId} className="text-xs font-medium text-muted-foreground">{columnLabel}</span>
          <Select value={current} onValueChange={setSelected}>
            <SelectTrigger
              aria-labelledby={labelId}
              className="h-auto min-h-11 gap-2 text-left wrap-anywhere [&>span]:line-clamp-none [&>svg]:shrink-0"
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent className="max-h-[var(--radix-select-content-available-height)] w-[var(--radix-select-trigger-width)]">
              {columns.map((column) => (
                <SelectItem key={column} value={column} className="min-h-11 wrap-anywhere">
                  {column}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      )}
      <div className={cn("overflow-x-auto border-y", className)}>
        <table className="w-full table-fixed border-collapse text-sm">
          <caption className="sr-only">{caption}</caption>
          {showColumnGroup && (
            <>
              <colgroup span={1} />
              <colgroup span={visibleColumns.length} />
            </>
          )}
          <thead>
            {showColumnGroup && (
              <tr>
                <th scope="col" rowSpan={2} className={cn(STICKY_SEGMENT_CELL, "py-2 font-medium")}>
                  {rowLabel}
                  <span className="block text-xs text-muted-foreground">{formatterLabel}</span>
                </th>
                <th scope="colgroup" colSpan={visibleColumns.length} className="border-b py-2 text-center font-medium">
                  {columnLabel}
                </th>
              </tr>
            )}
            <tr className="border-b border-border">
              {!showColumnGroup && <th scope="col" className="py-2 text-left font-medium">{rowLabel}</th>}
              {visibleColumns.map((column) => (
                <th
                  key={column}
                  scope="col"
                  className={cn(compact ? "w-28" : "w-32", "px-2 py-2 text-center font-medium [overflow-wrap:anywhere]")}
                  title={column}
                >
                  {hasSelector ? (
                    <>{formatterLabel}<span className="sr-only"> for {column}</span></>
                  ) : column}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row} className="border-b last:border-0">
                <th scope="row" className={cn(compact ? "pr-2 text-left" : STICKY_SEGMENT_CELL, "py-3 font-medium [overflow-wrap:anywhere]")} title={row}>
                  {row}
                </th>
                {visibleColumns.map((column) => {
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
    </>
  );
}
