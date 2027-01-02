import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { ArrowRight } from "lucide-react";

import { AgreementIndexOverview } from "@/components/AgreementIndexOverview";
import { BROWSE_DEALS_HREF } from "@/components/navigation-links";
import { PageShell } from "@/components/PageShell";
import { PublishedFiguresNote } from "@/components/PublishedFiguresNote";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { useAgreementSummary } from "@/hooks/use-agreement-summary";
import { formatCount, formatDateValue } from "@/lib/format-utils";
import { forPublishedRelease, published } from "@/lib/published-release";
import figures from "@/data/agreement-index.json";

const release = forPublishedRelease(figures);
const initialStatus = release && {
  ...release.status,
  years: release.status.years.map(({ color, ...row }) => {
    if (color !== "green" && color !== "yellow" && color !== "red" && color !== "gray") {
      throw new Error("Invalid status in published figures");
    }
    return { ...row, color } as const;
  }),
};

const years = [...new Set(figures.dealTypes.years.map(({ year }) => year))].sort((a, b) => b - a);

// Unlike formatCount in format-utils, shows "—" (not "0") for a missing value.
const formatCountOrDash = (value: number | null | undefined) =>
  typeof value === "number" ? formatCount(value) : "—";

function DatasetTotal({
  label,
  value,
  description,
  loading,
}: {
  label: string;
  value: ReactNode;
  description: string;
  loading: boolean;
}) {
  return (
    <div className="grid min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1 py-4 sm:block sm:py-6">
      <dt className="text-sm font-medium">{label}</dt>
      <dd className="col-start-2 row-span-2 row-start-1 flex min-h-8 items-center text-xl font-[540] tracking-[-0.045em] tabular-nums sm:my-1 sm:min-h-[1lh] sm:text-[clamp(1.5rem,3vw,2.5rem)] sm:leading-tight">
        {loading ? (
          <>
            <Skeleton className="h-7 w-28" />
            <span className="sr-only">Loading</span>
          </>
        ) : (
          value
        )}
      </dd>
      <dd className="text-xs text-muted-foreground">{description}</dd>
    </div>
  );
}

export default function AgreementIndex() {
  const { summary: live, isLoading: pending, error } = useAgreementSummary();
  const summary = live ?? release?.summary;
  const coverageChanged = live && release && (
    live.processed_agreements !== release.summary.processed_agreements ||
    live.sections !== release.summary.sections ||
    live.latest_filing_date !== release.summary.latest_filing_date
  );
  const isLoading = pending && !summary;
  // Processed agreements are the ones users can browse and search.
  const processed = summary?.processed_agreements ?? null;
  const ingested = summary?.agreements ?? null;
  const sections = summary?.sections ?? null;
  const latestFilingDate = summary?.latest_filing_date ?? null;

  return (
    <PageShell
      layout="data"
      title="Agreement index"
      description={
        <span className="prose-copy">
          Coverage of merger and acquisition agreements filed with the SEC since 2000.
          The filing year can differ from the year a deal was announced or closed.
        </span>
      }
      actions={
        <Button asChild>
          <Link to={BROWSE_DEALS_HREF}>
            Browse all deals
            <ArrowRight aria-hidden="true" />
          </Link>
        </Button>
      }
    >
      <section aria-label="Dataset totals" aria-busy={isLoading}>
        <dl className="surface-mist panel-gutter mb-8 grid divide-y sm:grid-cols-3 sm:gap-5 sm:divide-y-0">
          <DatasetTotal
            label="Agreements"
            value={processed === null ? "—" : <span className="text-vermilion">{formatCount(processed)}</span>}
            description={processed !== null && ingested !== null
              ? `Searchable · ${formatCount(ingested)} ingested`
              : "Processed and searchable"}
            loading={isLoading}
          />
          <DatasetTotal
            label="Sections"
            value={formatCountOrDash(sections)}
            description="Indexed across processed agreements"
            loading={isLoading}
          />
          <DatasetTotal
            label="Latest filing"
            value={latestFilingDate ? formatDateValue(latestFilingDate) : "—"}
            description="Most recent filing ingested"
            loading={isLoading}
          />
        </dl>
        {error && summary && !live && <div className="mb-8"><PublishedFiguresNote parts={["totals"]} /></div>}
        {error && !summary && (
          <p className="mb-4 text-sm text-muted-foreground" role="status">
            Dataset totals are unavailable right now.
          </p>
        )}
      </section>

      <AgreementIndexOverview
        slowTotals={pending && !!release}
        initialStatus={coverageChanged ? undefined : initialStatus}
        initialDealTypes={coverageChanged ? undefined : release?.dealTypes}
      />
      <nav aria-labelledby="filing-years" className="pt-6 sm:pt-8">
        <h2 id="filing-years" className="text-lg font-semibold tracking-tight">Agreements by filing year</h2>
        <ul className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-sm tabular-nums">
          {years.map((year) => (
            <li key={year}>
              <Link to={`/agreements/year/${year}`} className="text-primary underline-offset-4 hover:underline">{year}</Link>
            </li>
          ))}
        </ul>
      </nav>
      <div className="prose-copy space-y-2 pt-6 text-sm text-muted-foreground sm:pt-8 [&_a]:underline [&_a]:underline-offset-4">
        {published && (
          <p>
            The <Link to="/bulk-data">{formatDateValue(published.version)} release</Link> contains{" "}
            {formatCount(published.count)} searchable agreements and {formatCount(published.sections)} sections.
          </p>
        )}
        <p>
          Check <Link to="/sources-methods">sources and methods</Link> before comparing{" "}
          <Link to="/trends-analyses">M&amp;A trends</Link> or <Link to="/leaderboards">law firm rankings</Link>.
        </p>
      </div>
    </PageShell>
  );
}
