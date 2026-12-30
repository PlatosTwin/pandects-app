import { ArrowDownToLine, ArrowUpRight, Check, Copy, FileJson, Terminal } from "lucide-react";
import { Link } from "react-router-dom";
import { PageHeader } from "@/components/PageHeader";
import { SectionHeader } from "@/components/SectionHeader";
import { SplitIntro } from "@/components/SplitIntro";
import "@/components/data-access.css";
import { formatDumpSize } from "@/lib/format-utils";
import { API_BASE_URL } from "@/lib/api-config";
import { getDocsUrl } from "@/lib/docs-url";
import { formatDumpTimestamp } from "@/lib/dump-timestamp";
import { published, publishedDumps } from "@/lib/published-release";
import { useDumps } from "@/hooks/use-insights";
import type { DumpInfo } from "@shared/insights";
import { trackEvent } from "@/lib/analytics";
import { PageShell } from "@/components/PageShell";
import { Button, buttonVariants } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { ErrorState } from "@/components/StateMessage";
import { CopyButton, useCopyToClipboard } from "@/components/ui/copy-button";
import { Eyebrow } from "@/components/ui/eyebrow";
import { ExternalLink } from "@/components/ui/external-link";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

// Fill the first screen of history so Usage stays below it while the list loads.
const historySkeletonRows = Array.from({ length: 8 }, (_, index) => index);

function trackDownload(dump: DumpInfo, downloadType: "sql" | "manifest") {
  trackEvent("bulk_download_click", {
    download_type: downloadType,
    dump_version: dump.timestamp,
    is_latest: dump.timestamp === "latest",
  });
  if (dump.timestamp !== "latest") {
    trackEvent("bulk_dated_download_click", {
      download_type: downloadType,
      dump_version: dump.timestamp,
    });
  }
}

function ManifestLink({ dump, latest = false }: { dump: DumpInfo | null; latest?: boolean }) {
  // The public bucket serves JSON for navigation, without cross-origin fetch access.
  return (
    <a
      className={latest
        ? "data-access aria-disabled:opacity-50"
        : buttonVariants({ variant: "ghost", size: "sm", className: "aria-disabled:opacity-50" })}
      href={dump?.manifest ?? undefined}
      onClick={() => dump?.manifest && trackDownload(dump, "manifest")}
      role={dump?.manifest ? undefined : "link"}
      aria-disabled={!dump?.manifest}
      target="_blank"
      rel="noopener noreferrer"
      aria-label={`Manifest for ${latest || !dump ? "latest release" : formatDumpTimestamp(dump.timestamp)} (opens in a new tab)`}
    >
      {latest ? (
        <>
          <FileJson aria-hidden="true" />
          <span>
            <strong>Manifest</strong>
            <small>File details and checksum as JSON</small>
          </span>
        </>
      ) : "Manifest"}
      <ArrowUpRight aria-hidden="true" />
    </a>
  );
}

function LatestActions({ dump, onCopied }: { dump: DumpInfo | null; onCopied: (ok: boolean) => void }) {
  const { copy, state } = useCopyToClipboard();
  const wgetUrl = dump?.sql && /^https?:\/\/[\w.:-]+\/[\w./-]+\.sql\.gz$/.test(dump.sql) ? dump.sql : null;
  const feedback =
    state === "copied" ? "Copied to clipboard" : state === "failed" ? "Copy failed. Try again." : "";
  return (
    <>
      <a
        className="data-access aria-disabled:opacity-50"
        href={dump?.sql ?? undefined}
        onClick={() => dump?.sql && trackDownload(dump, "sql")}
        role={dump?.sql ? undefined : "link"}
        aria-disabled={!dump?.sql}
        target="_blank"
        rel="noopener noreferrer"
        aria-label="Download SQL (opens in a new tab)"
      >
        <ArrowDownToLine aria-hidden="true" />
        <span>
          <strong>Download SQL</strong>
          <small>MariaDB · Compressed SQL dump</small>
        </span>
        <ArrowUpRight aria-hidden="true" />
      </a>
      <ManifestLink dump={dump} latest />
      <button
        type="button"
        className="data-access disabled:opacity-50"
        disabled={!wgetUrl}
        aria-label="Copy wget command for latest SQL"
        onClick={async () => {
          if (!wgetUrl) return;
          const ok = await copy(`wget ${wgetUrl}`);
          onCopied(ok);
        }}
      >
        <Terminal aria-hidden="true" />
        <span>
          <strong>Copy wget</strong>
          <small>{feedback || "Download the latest version in a terminal"}</small>
        </span>
        {state === "copied" ? <Check aria-hidden="true" /> : <Copy aria-hidden="true" />}
      </button>
      <span className="sr-only" role="status" aria-label="Copy wget">{feedback}</span>
    </>
  );
}

function DumpActions({ dump, className }: { dump: DumpInfo; className: string }) {
  return (
    <div className={className}>
      <Button asChild variant="outline" size="sm">
        <a
          href={dump.sql ?? undefined}
          onClick={() => dump.sql && trackDownload(dump, "sql")}
          aria-disabled={!dump.sql}
          target="_blank"
          rel="noopener noreferrer"
          aria-label={`Download SQL for ${formatDumpTimestamp(dump.timestamp)} (opens in a new tab)`}
        >
          Download SQL
        </a>
      </Button>

      <ManifestLink dump={dump} />
    </div>
  );
}

function downloadAndVerify(dump: DumpInfo | null, platform: "macOS" | "Linux") {
  // Only interpolate a fixed public URL and a validated digest into shell input.
  if (!dump?.sha256 || !/^[0-9a-f]{64}$/.test(dump.sha256)
    || !/^public_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$/.test(dump.timestamp)) return null;

  const file = `${dump.timestamp}.sql.gz`;
  if (dump.sql !== `https://bulk.pandects.org/dumps/${file}`) return null;
  const check = platform === "macOS" ? "shasum -a 256" : "sha256sum";
  return `curl -fLO ${dump.sql} && echo '${dump.sha256}  ${file}' | ${check} -c -`;
}

interface UsageCommand {
  id: string;
  caption: string;
  code: string;
  copyLabel: string;
  /** False while `code` is still a placeholder. */
  ready: boolean;
  copyTarget: string;
}

/** One shell command in the Usage section: caption, command line, copy button. */
function CommandRow({
  command,
  onCopied,
}: {
  command: UsageCommand;
  onCopied: (ok: boolean) => void;
}) {
  return (
    <li className="flex items-center gap-2 py-4">
      <div className="min-w-0 flex-1">
        <p className="text-sm font-medium text-foreground">{command.caption}</p>
        {/* Wraps at every width, so the whole command is always on screen. */}
        <pre className="mt-1 whitespace-pre-wrap font-mono text-[13px] leading-relaxed text-muted-foreground wrap-anywhere">
          {command.ready ? (
            <span aria-hidden="true" className="select-none text-muted-foreground">
              ${" "}
            </span>
          ) : null}
          <code>{command.code}</code>
        </pre>
      </div>
      <CopyButton
        value={command.code}
        label={command.copyLabel}
        disabled={!command.ready}
        onCopied={onCopied}
      />
    </li>
  );
}

export default function BulkData() {
  const docsUrl = getDocsUrl();
  const {
    dumps,
    isLoading,
    error,
    apiError,
    refetch: refetchDumps,
  } = useDumps();

  const formatSha256 = (sha256?: string | null, digits = 12) => {
    if (!sha256) return "—";
    if (sha256.length <= 2 * digits) return sha256;
    return `${sha256.slice(0, digits)}…${sha256.slice(-digits)}`;
  };

  // The publisher verifies dated downloads. A cached response cannot tell
  // us where the rolling alias points after a failed refresh.
  const savedDumps = error ? publishedDumps : undefined;
  const loading = isLoading && !savedDumps;
  const latestDump = error ? null : dumps.find((dump) => dump.timestamp === "latest") ?? null;
  const latestSha256 = latestDump?.sha256;
  // The "latest" alias has no date of its own; its dated twin shares the hash.
  const latestDatedTwin = latestDump
    ? dumps.find(
        (dump) =>
          dump.timestamp !== "latest" &&
          !!latestDump.sha256 &&
          dump.sha256 === latestDump.sha256,
      ) ?? null
    : null;
  const historyDumps = (savedDumps ?? dumps).filter((dump) => dump.timestamp !== "latest");
  const savedVersion = savedDumps && historyDumps[0];
  const showLatest = loading || latestDump !== null;
  const version = loading ? published?.version : latestDatedTwin?.timestamp;
  // The rolling alias can move while this page is open. Keep the latest
  // action's identity for analytics, but pin its files to the displayed hash.
  const latestActions = latestDump && latestDatedTwin
    ? { ...latestDump, sql: latestDatedTwin.sql, manifest: latestDatedTwin.manifest }
    : latestDump;

  const apiCommand = `curl ${API_BASE_URL}/v1/dumps`;
  const savedDate = savedVersion ? ` · ${formatDumpTimestamp(savedVersion.timestamp)}` : "";
  const usageCommands: UsageCommand[] = [
    ...(["macOS", "Linux"] as const).map((platform) => {
      const command = downloadAndVerify(savedVersion ?? latestDatedTwin, platform);
      return {
        id: platform,
        caption: `Download and verify on ${platform}${savedDate}`,
        code: command ?? (loading ? "Loading release…" : "Verified download unavailable."),
        copyLabel: `Copy download and verification command for ${platform}`,
        ready: !!command,
        copyTarget: "checksum_verify_latest",
      };
    }),
    {
      id: "api",
      caption: "Pull metadata for all dumps via API",
      code: apiCommand,
      copyLabel: "Copy API curl command",
      ready: true,
      copyTarget: "api_call",
    },
  ];

  const trackCopy = (copyTarget: string) => () => {
    trackEvent("bulk_copy_click", { copy_target: copyTarget });
  };

  return (
    <>
      <section aria-label="Latest version">
        <SplitIntro>
          <div>
            <PageHeader title="Bulk data" />
            {showLatest ? (
              <>
                {loading && <span className="sr-only" role="status">Loading latest version…</span>}
                <h2 id="bulk-latest-heading" className="text-base font-medium text-muted-foreground">
                  Latest version
                </h2>
                <div className="mt-1 text-[clamp(1.5rem,2.5vw,2rem)] font-[550] leading-tight tracking-[-0.045em] text-vermilion">
                  {version ? formatDumpTimestamp(version) : loading ? (
                    <Skeleton className="h-[1lh] w-64 max-w-full" />
                  ) : "Rolling download"}
                </div>
                {!loading && !latestDatedTwin ? (
                  <p className="mt-5 text-sm text-muted-foreground">
                    These links always point to the latest release. Choose a dated download below to verify its checksum.
                  </p>
                ) : (
                  <>
                    <dl className="mt-5 grid grid-cols-[auto_minmax(0,1fr)] items-center gap-x-3 gap-y-1 text-sm" aria-busy={loading}>
                      <dt className="text-muted-foreground">Download size</dt>
                      <dd className="font-medium tabular-nums">
                        {loading ? <Skeleton className="h-5 w-16" /> : formatDumpSize(latestDump?.size_bytes)}
                      </dd>
                      <dt className="text-muted-foreground">SHA256 hash</dt>
                      <dd className="flex items-center gap-1">
                        {loading ? (
                          <Skeleton className="h-8 w-56" />
                        ) : (
                          <>
                            <span className="truncate font-mono text-[13px]" title={latestDump?.sha256 ?? undefined}>
                              {formatSha256(latestDump?.sha256, 8)}
                            </span>
                            <CopyButton
                              className="shrink-0"
                              value={latestDump?.sha256 ?? ""}
                              disabled={!latestDump?.sha256}
                              label="Copy SHA256"
                            />
                          </>
                        )}
                      </dd>
                    </dl>
                    <a className="mt-4 inline-block text-sm underline underline-offset-4" href="#bulk-usage-heading">
                      Download and verify on macOS or Linux
                    </a>
                  </>
                )}
              </>
            ) : null}
          </div>
          <div>
            {showLatest ? (
              <LatestActions dump={loading ? null : latestActions} onCopied={trackCopy("wget_latest")} />
            ) : error ? (
              <ErrorState
                variant="inline"
                error={apiError ?? error}
                body={savedVersion
                  ? "We couldn't check the latest version. Dated downloads and checksums are still listed below."
                  : "Could not load the list of downloads. Check your connection and try again."}
                onRetry={() => void refetchDumps()}
              />
            ) : (
              <p className="text-sm text-muted-foreground">
                {historyDumps.length
                  ? "The latest release could not be verified. Choose a dated download below."
                  : "No dumps found."}
              </p>
            )}
          </div>
        </SplitIntro>
      </section>

      <PageShell layout="data" contentClassName="space-y-10 sm:space-y-12">
        <section id="sample" aria-labelledby="bulk-sample-heading" className="scroll-mt-24">
          <SectionHeader
            id="bulk-sample-heading"
            title="Sample of 60 agreements"
            description={
              <>
                18 columns including parties, filing dates, deal types, prices in USD, and SEC links. Missing values are blank.
                <span className="mt-1 block">
                  December 26, 2026 release · First 10 agreements by UUID for each filing year listed
                  (2000, 2005, 2010, 2015, 2020, and 2025).
                </span>
              </>
            }
            actions={
              <Button asChild variant="outline" className="h-auto min-h-10 whitespace-normal">
                <a href="/sample/pandects-agreements-2026-12-26.csv" download>
                  <ArrowDownToLine aria-hidden="true" />
                  Download CSV (21 KB)
                </a>
              </Button>
            }
          />
        </section>

        <section aria-labelledby="bulk-history-heading">
          <SectionHeader
            id="bulk-history-heading"
            title="Available downloads"
            description={
              <>
                Each free MariaDB dump includes SEC-filed M&amp;A agreements since 2000, full text, deal terms, and counsel.{" "}
                <Link className="underline underline-offset-4" to="/license/data">Data license</Link>
              </>
            }
          />

          {loading ? (
            <div role="status" aria-live="polite">
              <span className="sr-only">Loading dumps...</span>
              <div aria-hidden="true" className="mt-5 hidden border-y border-border lg:block">
                <div className="h-12 border-b border-border" />
                {historySkeletonRows.map((row) => (
                  <div
                    key={row}
                    className="flex items-center gap-12 border-b border-border py-3 last:border-b-0"
                  >
                    <div className="w-40">
                      <Skeleton className="h-5 w-32" />
                      {row === 0 ? (
                        <Skeleton className="mt-1 h-[22px] w-24 xl:hidden" />
                      ) : null}
                    </div>
                    <Skeleton className="h-8 w-56" />
                    <Skeleton className="ml-auto h-5 w-16" />
                    <div className="flex gap-2">
                      <Skeleton className="h-9 w-32" />
                      <Skeleton className="h-9 w-28" />
                    </div>
                  </div>
                ))}
              </div>
              <ul aria-hidden="true" className="mt-5 divide-y divide-border border-y border-border lg:hidden">
                {historySkeletonRows.map((row) => (
                  <li key={row} className="space-y-2 py-4">
                    <div className="flex items-start justify-between gap-3">
                      <div>
                        <Skeleton className="h-5 w-32" />
                        {row === 0 ? <Skeleton className="mt-1 h-[22px] w-28" /> : null}
                      </div>
                      <Skeleton className="h-4 w-16" />
                    </div>
                    <div>
                      <Skeleton className="h-4 w-24" />
                      <Skeleton className="mt-0.5 h-8 w-48 max-w-full" />
                    </div>
                    <div className="flex flex-wrap gap-2">
                      <Skeleton className="h-9 w-32" />
                      <Skeleton className="h-9 w-28" />
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          ) : error && !savedVersion ? (
            <ErrorState
              variant="inline"
              error={apiError ?? error}
              body="Could not load the list of downloads. Check your connection and try again."
              onRetry={() => void refetchDumps()}
            />
          ) : (
            <>
              <div className="mt-5 hidden border-y border-border lg:block">
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead className="pl-0 pr-3">Version</TableHead>
                      <TableHead className="px-3">SHA256 hash</TableHead>
                      <TableHead className="whitespace-nowrap px-3 text-right">Download size</TableHead>
                      <TableHead className="pl-3 pr-0 text-right">Actions</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {historyDumps.map((dump) => (
                      <TableRow key={dump.timestamp}>
                        <TableCell className="whitespace-nowrap py-3 pl-0 pr-3">
                          {/* Below xl the badge sits under the date: side by
                              side it pushes the action buttons out of the table. */}
                          <div className="flex flex-col items-start gap-1 xl:flex-row xl:items-center xl:gap-2">
                            <span className="font-medium text-foreground">
                              {formatDumpTimestamp(dump.timestamp)}
                            </span>
                            {latestSha256 && dump.sha256 === latestSha256 && (
                              <Badge variant="secondary">Same as latest</Badge>
                            )}
                          </div>
                        </TableCell>
                        <TableCell className="px-3 py-3">
                          <div className="flex items-center gap-1">
                            <span
                              className="max-w-xs truncate font-mono text-sm text-foreground/80"
                              title={dump.sha256 ?? undefined}
                            >
                              {formatSha256(dump.sha256)}
                            </span>
                            <CopyButton
                              value={dump.sha256 ?? ""}
                              disabled={!dump.sha256}
                              label="Copy SHA256"
                            />
                          </div>
                        </TableCell>
                        <TableCell className="whitespace-nowrap px-3 py-3 text-right text-sm tabular-nums text-foreground/90">
                          {formatDumpSize(dump.size_bytes)}
                        </TableCell>
                        <TableCell className="whitespace-nowrap py-3 pl-3 pr-0">
                          <DumpActions dump={dump} className="flex justify-end gap-2" />
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>

              <ul className="mt-5 divide-y divide-border border-y border-border lg:hidden">
                {historyDumps.map((dump) => (
                  <li key={dump.timestamp} className="space-y-2 py-4">
                    <div className="flex items-start justify-between gap-3">
                      <div>
                        <div className="text-sm font-semibold text-foreground">
                          {formatDumpTimestamp(dump.timestamp)}
                        </div>
                        {latestSha256 && dump.sha256 === latestSha256 && (
                          <Badge variant="secondary" className="mt-1">
                            Same as latest
                          </Badge>
                        )}
                      </div>
                      <div className="text-xs tabular-nums text-foreground/90">
                        {formatDumpSize(dump.size_bytes)}
                      </div>
                    </div>
                    <div>
                      <Eyebrow>SHA256 hash</Eyebrow>
                      <div className="mt-0.5 flex items-center gap-1">
                        <span className="truncate font-mono text-xs text-foreground/90">
                          {formatSha256(dump.sha256)}
                        </span>
                        <CopyButton
                          value={dump.sha256 ?? ""}
                          disabled={!dump.sha256}
                          label="Copy SHA256"
                        />
                      </div>
                    </div>
                    <DumpActions dump={dump} className="flex flex-wrap gap-2" />
                  </li>
                ))}
              </ul>
            </>
          )}
        </section>

        <div className="grid gap-10 lg:grid-cols-5 lg:gap-12">
          <section aria-labelledby="bulk-usage-heading" className="min-w-0 lg:col-span-3">
            <SectionHeader id="bulk-usage-heading" title="Usage" />
            <p className="mt-2 text-sm prose-copy">
              Use the{" "}
              <ExternalLink href={`${docsUrl}/docs/guides/bulk-data-schema#download-verify-and-import`}>import guide</ExternalLink>
              {" "}to skip triggers in older downloads that refer to the original database.
            </p>
            <ul className="mt-4 divide-y divide-border border-y border-border">
              {usageCommands.map((command) => (
                <CommandRow
                  key={command.id}
                  command={command}
                  onCopied={trackCopy(command.copyTarget)}
                />
              ))}
            </ul>
          </section>

          <section aria-labelledby="bulk-about-heading" className="min-w-0 lg:col-span-2">
            <SectionHeader id="bulk-about-heading" title="About the SQL dump" />
            <ul className="mt-4 space-y-4 text-sm prose-copy">
              <li>
                <ExternalLink href="https://bulk.pandects.org/dumps/latest.json">Latest release manifest</ExternalLink>
                <p>Save the dated filename and SHA-256 checksum to reproduce a download.</p>
              </li>
              <li>
                <ExternalLink href="https://mariadb.org/documentation/">MariaDB documentation</ExternalLink>
                <p>Install and configure MariaDB to load the SQL dump.</p>
              </li>
              <li>
                <ExternalLink href={`${docsUrl}/docs/guides/bulk-data-schema`}>Bulk data schema guide</ExternalLink>
                <p>See what each table contains.</p>
              </li>
              <li>
                <ExternalLink href="https://dbdocs.io/nmbogdan/Pandects">dbdocs.io</ExternalLink>
                <p>Explore column definitions and an interactive relationship diagram.</p>
              </li>
              <li>
                <ExternalLink href={`${docsUrl}/docs/guides/changelog`}>Changelog</ExternalLink>
                <p>Review schema and data changes by release and SHA256 hash.</p>
              </li>
            </ul>
          </section>
        </div>
      </PageShell>
    </>
  );
}
