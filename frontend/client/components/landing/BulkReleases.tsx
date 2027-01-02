import { ArrowRight, ArrowUpRight } from "lucide-react";
import { Link } from "react-router-dom";
import type { DumpInfo } from "@shared/insights";
import { ExternalLink } from "@/components/ui/external-link";
import { useChangelog } from "@/hooks/use-insights";
import { trackEvent } from "@/lib/analytics";
import { formatDateValue, formatNumberValue } from "@/lib/format-utils";
import { published } from "@/lib/published-release";

export function BulkReleases({ dumps }: { dumps: DumpInfo[] }) {
  const { data, isPending: pending, refetch } = useChangelog();
  const releases = data
    ? [...data.releases, ...published?.releases ?? []].slice(0, 3)
    : published?.releases;
  const isPending = pending && !releases?.length;

  return (
    <section className="bulk-releases" aria-labelledby="bulk-releases-title" aria-busy={isPending}>
      <div className="release-heading">
        <h2 id="bulk-releases-title">Bulk releases</h2>
        <Link
          to="/bulk-data"
          onClick={() =>
            trackEvent("landing_cta_click", { cta: "All downloads", to_path: "/bulk-data" })
          }
        >
          All downloads <ArrowRight size={15} aria-hidden="true" />
        </Link>
      </div>
      {isPending && <span className="sr-only">Loading releases…</span>}
      {isPending || releases?.length ? (
        <table aria-labelledby="bulk-releases-title" aria-hidden={isPending || undefined}>
          <thead>
            <tr>
              <th scope="col">Version</th>
              <th scope="col">Agreements</th>
              <th
                scope="col"
                className="leading-tight"
                title="All section rows in the dump, including those outside the search index"
              >
                Raw section rows
              </th>
              <th scope="col"><span className="sr-only">Manifest</span></th>
            </tr>
          </thead>
          <tbody>
            {isPending && [0, 1, 2].map((row) => (
              <tr key={row}>
                <th scope="row"><span className="landing-placeholder" /></th>
                <td><span className="landing-placeholder" /></td>
                <td><span className="landing-placeholder" /></td>
                <td />
              </tr>
            ))}
            {releases?.map((release) => {
              const counts = release.stats?.row_counts;
              const [date, revision] = release.version.split(".");
              // The "latest" alias changes at every release. Link to a fixed version.
              const manifest = dumps.find(
                (dump) => dump.timestamp !== "latest" && dump.sha256 === release.dump_sha256,
              )?.manifest;
              return (
                <tr key={release.dump_key}>
                  <th scope="row">
                    {formatDateValue(date)}{revision && ` (v${revision})`}
                  </th>
                  <td>{formatNumberValue(counts?.agreement_index_summary)}</td>
                  <td>{formatNumberValue(counts?.sections)}</td>
                  <td>
                    {manifest && (
                      <ExternalLink href={manifest} hideIcon>
                        <span className="sr-only">Manifest for {release.version}</span>
                        <ArrowUpRight size={15} aria-hidden="true" />
                      </ExternalLink>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      ) : (
        <div className="landing-status">
          <p>Release history is unavailable. <button onClick={() => void refetch()}>Try again</button></p>
        </div>
      )}
    </section>
  );
}
