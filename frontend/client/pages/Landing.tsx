import { ArrowDownToLine, ArrowRight, ArrowUpRight, Braces, Plug } from "lucide-react";
import { Link } from "react-router-dom";
import { AgreementsByYear } from "@/components/landing/AgreementsByYear";
import { BulkReleases } from "@/components/landing/BulkReleases";
import { DOCS_HOME_URL, DOCS_MCP_SETUP_URL } from "@/components/navigation-links";
import { ExternalLink } from "@/components/ui/external-link";
import { useAgreementStatusSummary, useDumps } from "@/hooks/use-insights";
import { buildStagedChartData, sumStagedTotals } from "@/lib/agreement-index-overview";
import { trackEvent } from "@/lib/analytics";
import { formatDumpSize, formatNumber } from "@/lib/format-utils";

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

function DataAccess({ size }: { size?: number | null }) {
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
          <small>MariaDB · {size ? formatDumpSize(size) + " compressed" : "Compressed SQL dump"}</small>
        </span>
        <ArrowRight aria-hidden="true" />
      </Link>
    </nav>
  );
}

export default function Landing() {
  const status = useAgreementStatusSummary();
  const { dumps } = useDumps();
  const years = buildStagedChartData(status.data?.years ?? []);
  const count = sumStagedTotals(years).processed;
  const first = years[0]?.year;
  const last = years.at(-1)?.year;

  return (
    <div className="landing">
      <div className="app-frame landing-pair landing-overview">
        <div>
          <h1>
            {years.length ? (
              <span className="landing-count">{formatNumber(count)} </span>
            ) : status.isLoading ? (
              <span className="landing-count loading-count" aria-hidden="true" />
            ) : null}
            M&amp;A agreements
          </h1>
          <p>
            Deal terms, counsel and full text from SEC filings
            {first && last ? `, ${first === last ? first : `${first}–${last}`}` : ""}.
          </p>
        </div>
        <DataAccess size={dumps[0]?.size_bytes} />
      </div>
      <div className="landing-inventory">
        <div className="app-frame landing-pair">
          <AgreementsByYear
            years={years}
            loading={status.isLoading}
            retry={() => void status.refetch()}
          />
          <BulkReleases dumps={dumps} />
        </div>
      </div>
    </div>
  );
}
