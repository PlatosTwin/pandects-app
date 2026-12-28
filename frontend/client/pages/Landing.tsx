import { ArrowDownToLine, ArrowRight, ArrowUpRight, Braces, Plug } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { SplitIntro } from "@/components/SplitIntro";
import { AgreementsByYear } from "@/components/landing/AgreementsByYear";
import { BulkReleases } from "@/components/landing/BulkReleases";
import { DOCS_HOME_URL, DOCS_MCP_SETUP_URL } from "@/components/navigation-links";
import { ExternalLink } from "@/components/ui/external-link";
import { useAgreementStatusSummary, useDumps } from "@/hooks/use-insights";
import { buildStagedChartData, sumStagedTotals } from "@/lib/agreement-index-overview";
import { trackEvent } from "@/lib/analytics";
import { formatDateValue, formatDumpSize, formatNumber } from "@/lib/format-utils";
import { published } from "@/lib/published-release";
import "./Landing.css";

const integrations = [
  {
    icon: Plug,
    title: "Connect via MCP",
    description: "Use Pandects in Claude, ChatGPT or Codex",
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
      {integrations.map(({ icon: Icon, title, description, href, cta }) => (
        <ExternalLink
          key={href}
          href={href}
          className="data-access"
          hideIcon
          onClick={() => trackEvent("landing_cta_click", { cta, href })}
        >
          <Icon aria-hidden="true" />
          <span>
            <strong>{title}</strong>
            <small>{description}</small>
          </span>
          <ArrowUpRight aria-hidden="true" />
        </ExternalLink>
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
            MariaDB · {size ? `${formatDumpSize(size)} compressed` : loading ? (
              <>
                <span className="landing-placeholder dump-size" aria-hidden="true" />
                <span className="sr-only">Compressed SQL dump</span>
              </>
            ) : "Compressed SQL dump"}
          </small>
        </span>
        <ArrowRight aria-hidden="true" />
      </Link>
    </nav>
  );
}

export default function Landing() {
  const status = useAgreementStatusSummary();
  const { dumps, isLoading: loadingDumps } = useDumps();
  // Store the filing year across refreshes. A null cutoff follows the newest year.
  const [cutoff, setCutoff] = useState<number | null>(null);
  const years = buildStagedChartData(status.data?.years ?? []);
  const chosen = years.findIndex((row) => row.year === cutoff);
  const index = chosen < 0 ? years.length - 1 : chosen;
  const selected = years[index];
  const total = sumStagedTotals(years.slice(0, index + 1)).processed;
  const count = selected ? total : published?.count;
  const selectYear = (i: number) => setCutoff(i === years.length - 1 ? null : years[i].year);

  return (
    <div className="landing">
      <SplitIntro>
        <div className="landing-overview">
          <h1>
            {count != null ? (
              <span className="landing-count">{formatNumber(count)} </span>
            ) : status.isLoading ? (
              <span className="landing-count loading-count" aria-hidden="true" />
            ) : null}
            M&amp;A agreements
          </h1>
          <p>
            Deal terms, counsel and full text from SEC filings
            {selected ? (
              <> <span className="cutoff">through {selected.year}</span>.</>
            ) : status.isLoading ? (
              <> <span className="landing-placeholder date-range" aria-hidden="true" /></>
            ) : published ? `. ${formatDateValue(published.version)} release.` : "."}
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
            ) : status.isLoading && (
              <span className="landing-placeholder" aria-hidden="true" />
            )}
          </div>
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
            loading={status.isLoading}
            retry={() => void status.refetch()}
          />
          <BulkReleases dumps={dumps} />
        </div>
      </div>
    </div>
  );
}
