import { ArrowDownToLine, ArrowRight, Braces, FileText, Plug, Search } from "lucide-react";
import { lazy, memo, type ReactElement, Suspense, useState } from "react";
import { Link } from "react-router-dom";
import { SplitIntro } from "@/components/SplitIntro";
import { AgreementsByYear } from "@/components/landing/AgreementsByYear";
import { BulkReleases } from "@/components/landing/BulkReleases";
import { BROWSE_DEALS_HREF, DOCS_HOME_URL, DOCS_MCP_SETUP_URL } from "@/components/navigation-links";
import { ActionLink } from "@/components/ActionLink";
import { ErrorBoundary, ErrorRecoveryButton } from "@/components/ErrorBoundary";
import { PublishedFiguresNote, SlowFiguresNote } from "@/components/PublishedFiguresNote";
import { useAgreementDealTypesSummary, useChangelog, useDumps } from "@/hooks/use-insights";
import { filingYearTotals } from "@shared/filing-years";
import { trackEvent } from "@/lib/analytics";
import { formatDateValue, formatDumpSize, formatNumber } from "@/lib/format-utils";
import { published, publishedDumps } from "@/lib/published-release";
import { prefersReducedMotion } from "@/lib/scroll";
import "./Landing.css";

const integrations = [
  {
    icon: Plug,
    title: "Connect via MCP",
    description: "Use Pandects in Claude, ChatGPT, or Codex",
    href: DOCS_MCP_SETUP_URL,
    cta: "Connect to MCP",
  },
  {
    icon: Braces,
    title: "Use the REST API",
    description: "Query deals and sections as JSON",
    href: DOCS_HOME_URL,
    cta: "Use the REST API",
  },
];

function DataAccess({ size, loading }: { size?: number | null; loading: boolean }) {
  return (
    <nav aria-label="Get the data">
      {integrations.map(({ icon, title, description, href, cta }) => (
        <ActionLink
          key={href}
          icon={icon}
          title={title}
          description={description}
          href={href}
          onClick={() => trackEvent("landing_cta_click", { cta, href })}
        />
      ))}
      <Link
        to="/bulk-data"
        className="data-access"
        onClick={() =>
          trackEvent("landing_cta_click", { cta: "Bulk data", to_path: "/bulk-data" })
        }
      >
        <ArrowDownToLine aria-hidden="true" />
        <span>
          <strong>Download the database</strong>
          <small>
            Free · MariaDB · {size ? `${formatDumpSize(size)} compressed` : loading ? (
              <>
                <span className="landing-placeholder dump-size" aria-hidden="true" />
                <span className="sr-only">Compressed SQL dump</span>
              </>
            ) : "Compressed SQL dump"}
          </small>
        </span>
        <ArrowRight aria-hidden="true" />
      </Link>
      <Link to={BROWSE_DEALS_HREF} className="data-access">
        <Search aria-hidden="true" />
        <span>
          <strong>Browse deals</strong>
          <small>Filter by company, year, or deal type</small>
        </span>
        <ArrowRight aria-hidden="true" />
      </Link>
      <a
        href="#example"
        className="data-access"
        onClick={(event) => {
          trackEvent("landing_cta_click", { cta: "Example agreement", to_path: "/#example" });
          const example = document.getElementById("example");
          if (!example || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
          // With #example in the address, Back from an agreement would return
          // to the top of the example instead of where the visitor left it.
          event.preventDefault();
          example.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth" });
          example.focus({ preventScroll: true });
        }}
      >
        <FileText aria-hidden="true" />
        <span>
          <strong>See an example deal</strong>
          <small>Cisco’s $28 billion purchase of Splunk</small>
        </span>
        <ArrowRight className="rotate-90" aria-hidden="true" />
      </a>
    </nav>
  );
}

const LazyExampleAgreement = lazy(() => import("@/components/landing/ExampleAgreement"));

// React drops the prerendered section if the address changes before the
// section's code arrives, as it does when a visitor skips to the content.
// Show the same HTML until then, or for good if the code cannot load.
const prerendered = typeof document === "undefined" ? undefined : document.getElementById("example")?.outerHTML;
const standIn = prerendered
  ? <div dangerouslySetInnerHTML={{ __html: prerendered }} />
  : <div className="example-loading" />;

// Memoized so that a moving year slider does not re-render the example.
const ExampleSlot = memo(function ExampleSlot({ children }: { children: ReactElement }) {
  return (
    <ErrorBoundary
      scope="example"
      fallback={(recovery) => (
        <>
          <div role="alert" className="app-frame example-failed">
            <p>The example deal’s controls could not load.</p>
            <ErrorRecoveryButton {...recovery} />
          </div>
          {prerendered ? standIn : null}
        </>
      )}
    >
      <Suspense fallback={standIn}>{children}</Suspense>
    </ErrorBoundary>
  );
});

const lazyExample = <LazyExampleAgreement />;

/** The browser loads the example's code after the page. The prerenderer passes it in directly. */
export default function Landing() {
  return <LandingPage example={lazyExample} />;
}

export function LandingPage({ example }: { example: ReactElement }) {
  const deals = useAgreementDealTypesSummary();
  const { dumps: liveDumps, isLoading: loadingDumps, isPlaceholder: savedDumps, error: dumpsError } = useDumps();
  const changelog = useChangelog();
  const lostDumps = Boolean(dumpsError) && liveDumps.length === 0;
  const dumps = lostDumps ? publishedDumps ?? [] : liveDumps;
  // The release built into the page stands in for each answer that did not come.
  const parts = (deals: unknown, dumps: unknown, releases: unknown) => published
    ? [!!deals && "agreement counts", !!dumps && "download size", !!releases && "release list"]
    : [];
  const failed = parts(deals.error && !deals.data, lostDumps, changelog.isError && !changelog.data);
  const loading = parts(deals.isLoading, savedDumps, changelog.isPending);
  // Store the filing year across refreshes. A null cutoff follows the newest year.
  const [cutoff, setCutoff] = useState<number | null>(null);
  const points = deals.data ? filingYearTotals(deals.data.years) : published?.filingYears ?? [];
  const years = points.map(([year, processed]) => ({ year, processed }));
  const loadingYears = !deals.data && !deals.error && years.length === 0;
  const chosen = years.findIndex((row) => row.year === cutoff);
  const index = chosen < 0 ? years.length - 1 : chosen;
  const selected = years[index];
  const total = years.slice(0, index + 1).reduce((sum, row) => sum + row.processed, 0);
  const count = selected ? total : published?.count;
  const selectYear = (i: number) => setCutoff(i === years.length - 1 ? null : years[i].year);

  return (
    <div className="landing">
      <SplitIntro>
        <div className="landing-overview">
          <h1>
            {count != null ? (
              <span className="landing-count">{formatNumber(count)} </span>
            ) : loadingYears ? (
              <span className="landing-count loading-count" aria-hidden="true" />
            ) : null}
            M&amp;A agreements
          </h1>
          <p>
            Deal terms, counsel, and full text from SEC filings
            {selected ? (
              <> <span className="cutoff">through {selected.year}</span>.</>
            ) : loadingYears ? (
              <> <span className="landing-placeholder date-range" aria-hidden="true" />.</>
            ) : published ? `. ${formatDateValue(published.version)} release.` : "."}{" "}
            <Link to="/license">Free, open-source database</Link>.
          </p>
          <div className="coverage-ruler">
            {years.length > 1 ? (
              <>
                <span aria-hidden="true">{years[0].year}</span>
                <div className="coverage-scale">
                  <div className="coverage-ticks" aria-hidden="true">
                    {years.map(({ year }, i) => (
                      <span key={year} data-later={i > index} />
                    ))}
                    <span className="coverage-grip" style={{ left: `${100 * index / (years.length - 1)}%` }} />
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={years.length - 1}
                    value={index}
                    aria-label="Agreements filed through year"
                    aria-valuetext={`${selected.year}, ${formatNumber(total)} agreements since ${years[0].year}`}
                    onChange={(event) => selectYear(event.target.valueAsNumber)}
                  />
                </div>
                <span aria-hidden="true">{years[years.length - 1].year}</span>
              </>
            ) : loadingYears && (
              <span className="landing-placeholder" aria-hidden="true" />
            )}
          </div>
          {failed.some(Boolean) && <div className="pt-4"><PublishedFiguresNote parts={failed} /></div>}
          <SlowFiguresNote parts={loading} />
        </div>
        <DataAccess size={dumps[0]?.size_bytes} loading={loadingDumps} />
      </SplitIntro>
      <div className="landing-inventory">
        <div className="app-frame split-pair">
          <AgreementsByYear
            years={years}
            index={index}
            onSelect={selectYear}
            total={total}
            loading={loadingYears}
            retry={() => void deals.refetch()}
          />
          <BulkReleases dumps={dumps} />
        </div>
      </div>
      <ExampleSlot>{example}</ExampleSlot>
    </div>
  );
}
