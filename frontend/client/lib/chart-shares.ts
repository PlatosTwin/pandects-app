type AnnualRow = { year: number } & Record<string, number>;

/** Keep plotted shares and their tabular equivalents on the same denominator. */
export function annualShares(row: AnnualRow, series: readonly { key: string }[]): AnnualRow {
  const total = series.reduce((sum, { key }) => sum + (row[key] ?? 0), 0);
  const shares: AnnualRow = { year: row.year };
  for (const { key } of series) {
    shares[key] = total > 0 ? Math.round(((row[key] ?? 0) / total) * 1000) / 10 : 0;
  }
  return shares;
}
