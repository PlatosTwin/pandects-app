import { Bar, BarChart, CartesianGrid, XAxis, YAxis } from "recharts";
import type { EntityProfile } from "@shared/entities";
import { ChartDataTable } from "@/components/ChartDataTable";
import { ChartPanel } from "@/components/ChartPanel";
import {
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
} from "@/components/ui/chart";
import { CHART_GRID_STROKE, CHART_SERIES_COLORS } from "@/lib/chart-palette";
import { formatCompactCurrencyValue, formatCount } from "@/lib/format-utils";
import { ROLE_LABELS } from "./labels";

/** Deals per filing year, split by the entity's role. */
export function EntityYears({ profile }: { profile: EntityProfile }) {
  const labels = ROLE_LABELS[profile.kind];
  const config = {
    target: { label: labels.target, color: CHART_SERIES_COLORS.blue },
    acquirer: { label: labels.acquirer, color: CHART_SERIES_COLORS.teal },
  };
  const bothInOne = profile.target_count + profile.acquirer_count > profile.deal_count;
  const summary = `Deals by filing year, ${profile.years.at(0)?.year} to ${profile.years.at(-1)?.year}.`;

  return (
    <ChartPanel
      id="entity-years"
      title="Deals by filing year"
      description={
        <span className="prose-copy">
          Counts of this {profile.kind}’s deals in Pandects, by the year each agreement was filed.
          {bothInOne ? " A deal with both roles appears in both colors." : null}
        </span>
      }
    >
      <ChartContainer
        className="aspect-auto h-[220px] w-full min-w-0 tabular-nums sm:h-[280px]"
        config={config}
        role="img"
        aria-label={`Stacked bar chart. ${summary} The table below has the values.`}
      >
        <BarChart data={profile.years} margin={{ top: 6, right: 4, left: 0, bottom: 0 }}>
          <CartesianGrid vertical={false} stroke={CHART_GRID_STROKE} />
          <XAxis dataKey="year" tickMargin={6} minTickGap={16} />
          <YAxis allowDecimals={false} width={32} />
          <ChartTooltip content={<ChartTooltipContent />} />
          <ChartLegend content={<ChartLegendContent />} />
          {(["target", "acquirer"] as const).map((role) => (
            <Bar
              key={role}
              dataKey={role}
              name={labels[role]}
              stackId="deals"
              fill={config[role].color}
              stroke="hsl(var(--card))"
              strokeWidth={1}
              isAnimationActive={false}
            />
          ))}
        </BarChart>
      </ChartContainer>
      <ChartDataTable
        summary="View annual figures"
        caption={`${summary} Reported value adds only the deals that state one.`}
        columns={["Filing year", "Deals", labels.target, labels.acquirer, "Reported value", "Deals with a value"]}
        rows={[...profile.years].reverse().map((row) => ({
          label: row.year,
          values: [
            formatCount(row.deals),
            formatCount(row.target),
            formatCount(row.acquirer),
            row.reported_count ? formatCompactCurrencyValue(row.reported_value) : null,
            formatCount(row.reported_count),
          ],
        }))}
      />
    </ChartPanel>
  );
}
