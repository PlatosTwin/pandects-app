import type { EntityKind, EntityRanked } from "@shared/entities";
import { EntityLink } from "@/components/entity/EntityName";
import { formatCount } from "@/lib/format-utils";

/** The names that come up most across an entity's deals. */
export function EntityRanking({
  title,
  kind,
  rows,
  total,
}: {
  title: string;
  /** What the rows are, so their links go to the right profile. */
  kind: EntityKind;
  rows: EntityRanked[];
  total: number;
}) {
  if (!rows.length) return null;
  const most = Math.max(...rows.map((row) => row.deal_count));
  return (
    <section className="chart-panel flex flex-col" aria-label={title}>
      <h2 className="text-xl font-[580] leading-tight tracking-[-0.035em]">{title}</h2>
      <p className="mt-1 text-xs text-muted-foreground">
        {total > rows.length ? `Top ${rows.length} of ${formatCount(total)}, by deals` : "By deals"}
      </p>
      <ol className="mt-3 space-y-3 text-sm">
        {rows.map((row) => (
          <li key={row.name}>
            <div className="flex items-baseline justify-between gap-3">
              <span className="min-w-0 wrap-anywhere">
                {row.slug ? (
                  <EntityLink kind={kind} slug={row.slug}>{row.name}</EntityLink>
                ) : row.name}
              </span>
              <span className="tabular-nums font-medium">
                {formatCount(row.deal_count)}
                <span className="sr-only"> {row.deal_count === 1 ? "deal" : "deals"}</span>
              </span>
            </div>
            <div aria-hidden="true" className="intel-bar">
              <div style={{ width: `${(100 * row.deal_count) / most}%` }} />
            </div>
          </li>
        ))}
      </ol>
    </section>
  );
}
