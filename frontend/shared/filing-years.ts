// Every searchable, dated agreement has one deal type (including "unknown").
// A processing status can still be yellow when verified XML has no sections.
export function filingYearTotals(rows: readonly { year: number; count: number }[]) {
  const totals = new Map<number, number>();
  for (const { year, count } of rows) totals.set(year, (totals.get(year) ?? 0) + count);
  return [...totals].sort(([a], [b]) => a - b);
}
