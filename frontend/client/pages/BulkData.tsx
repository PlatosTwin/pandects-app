import { ArrowDownToLine, ArrowUpRight, Check, Copy, FileJson, Terminal } from "lucide-react";
import { SectionHeader } from "@/components/SectionHeader";
import { formatDumpSize } from "@/lib/format-utils";
import { API_BASE_URL } from "@/lib/api-config";
import { getDocsUrl } from "@/lib/docs-url";
import { formatDumpTimestamp } from "@/lib/dump-timestamp";
import { useDumps } from "@/hooks/use-insights";
import type { DumpInfo } from "@shared/insights";
import { trackEvent } from "@/lib/analytics";
import { downloadBlob } from "@/lib/csv-export";
import { logger } from "@/lib/logger";
import { toast } from "@/hooks/use-toast";
import { PageShell } from "@/components/PageShell";
import { Button } from "@/components/ui/button";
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

const downloadManifest = async (url: string) => {
  try {
    const res = await fetch(url);
    if (!res.ok) {
      trackEvent("api_error", {
        endpoint: "bulk/manifest",
        status: res.status,
      });
      throw new Error(`HTTP ${res.status}`);
    }
    const blob = await res.blob();
    downloadBlob(blob, url.split("/").pop()!);
  } catch (e) {
    if (import.meta.env.DEV) {
      logger.error("Failed to download manifest", e);
    }
    trackEvent("api_error", {
      endpoint: "bulk/manifest",
      kind:
        e instanceof TypeError && e.message.includes("fetch")
          ? "network"
          : "unknown",
    });
    toast({
      title: "Download failed",
      description: "Could not download the manifest. Try again.",
      variant: "destructive",
    });
  }
};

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

function saveManifest(dump: DumpInfo) {
  if (!dump.manifest) return;
  trackDownload(dump, "manifest");
  void downloadManifest(dump.manifest);
}

function LatestActions({ dump, onCopied }: { dump: DumpInfo; onCopied: (ok: boolean) => void }) {
  const { copy, state } = useCopyToClipboard();
  const feedback =
    state === "copied" ? "Copied to clipboard" : state === "failed" ? "Copy failed. Try again." : "";
  return (
    <div>
      <a
        className="data-access aria-disabled:opacity-50"
        href={dump.sql ?? undefined}
        onClick={() => dump.sql && trackDownload(dump, "sql")}
        aria-disabled={!dump.sql}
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
      <button
        type="button"
        className="data-access disabled:opacity-50"
        disabled={!dump.manifest}
        onClick={() => saveManifest(dump)}
        aria-label="Manifest"
      >
        <FileJson aria-hidden="true" />
        <span>
          <strong>Manifest</strong>
          <small>File details and checksum as JSON</small>
        </span>
        <ArrowDownToLine aria-hidden="true" />
      </button>
      <button
        type="button"
        className="data-access disabled:opacity-50"
        disabled={!dump.sql}
        aria-label="Copy wget command for latest SQL"
        onClick={async () => {
          if (!dump.sql) return;
          const ok = await copy(`wget ${dump.sql}`);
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
    </div>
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
          aria-label="Download SQL (opens in a new tab)"
        >
          Download SQL
        </a>
      </Button>

      <Button
        type="button"
        variant="ghost"
        size="sm"
        disabled={!dump.manifest}
        onClick={() => saveManifest(dump)}
      >
        Manifest
      </Button>
    </div>
  );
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
    latestSha256,
    latestSqlUrl,
    isLoading: loading,
    error,
    apiError,
    refetch: refetchDumps,
  } = useDumps();

  const formatSha256 = (sha256?: string | null) => {
    if (!sha256) return "—";
    if (sha256.length <= 24) return sha256;
    return `${sha256.slice(0, 12)}…${sha256.slice(-12)}`;
  };

  const latestDump = dumps.find((dump) => dump.timestamp === "latest") ?? null;
  // The "latest" alias has no date of its own; its dated twin shares the hash.
  const latestDatedTwin = latestDump
    ? dumps.find(
        (dump) =>
          dump.timestamp !== "latest" &&
          !!latestDump.sha256 &&
          dump.sha256 === latestDump.sha256,
      ) ?? null
    : null;
  const historyDumps = dumps.filter((dump) => dump.timestamp !== "latest");

  const apiCommand = `curl ${API_BASE_URL}/v1/dumps`;
  const wgetCommand = latestSqlUrl
    ? `wget ${latestSqlUrl}`
    : loading
      ? "Loading latest URL..."
      : "wget <latest SQL URL>";
  const checksumCommand = latestSha256
    ? `echo "${latestSha256}  latest.sql.gz" | sha256sum -c -`
    : loading
      ? "Loading latest SHA256..."
      : 'echo "<SHA256>  latest.sql.gz" | sha256sum -c -';
  const usageCommands: UsageCommand[] = [
    {
      id: "wget",
      caption: "Download latest version with wget",
      code: wgetCommand,
      copyLabel: "Copy wget command for latest SQL",
      ready: Boolean(latestSqlUrl),
      copyTarget: "wget_latest",
    },
    {
      id: "checksum",
      caption: "Verify the checksum",
      code: checksumCommand,
      copyLabel: "Copy checksum verification command",
      ready: Boolean(latestSha256),
      copyTarget: "checksum_verify_latest",
    },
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
    <PageShell layout="data" title="Bulk Data">
      <div className="space-y-10 sm:space-y-12">
        <section aria-label="Latest version">
          {loading ? (
            <div
              className="grid items-center gap-6 min-[821px]:grid-cols-2 min-[821px]:gap-[clamp(42px,7.3vw,116px)]"
              role="status"
              aria-live="polite"
            >
              <span className="sr-only">Loading dumps...</span>
              <div aria-hidden="true">
                <Skeleton className="h-5 w-28" />
                <Skeleton className="mt-3 h-10 w-80 max-w-full" />
                <Skeleton className="mt-5 h-5 w-44" />
                <Skeleton className="mt-3 h-9 w-64 max-w-full" />
              </div>
              <div aria-hidden="true" className="divide-y divide-border border-y border-border">
                {[0, 1, 2].map((row) => (
                  <div key={row} className="flex h-[72px] items-center min-[701px]:h-[85px]">
                    <Skeleton className="h-10 w-2/3" />
                  </div>
                ))}
              </div>
            </div>
          ) : error ? (
            <ErrorState
              variant="inline"
              error={apiError ?? error}
              body="Could not load the list of downloads. Check your connection and try again."
              onRetry={() => void refetchDumps()}
            />
          ) : latestDump ? (
            <div className="grid items-center gap-6 min-[821px]:grid-cols-2 min-[821px]:gap-[clamp(42px,7.3vw,116px)]">
              <div className="min-w-0">
                <h2 id="bulk-latest-heading">
                  <span
                    className={latestDatedTwin ? "block text-base font-medium text-muted-foreground" : undefined}
                  >
                    Latest version
                  </span>
                  {latestDatedTwin && (
                    <span className="mt-1 block text-[clamp(1.6rem,3.3vw,2.8rem)] font-[550] leading-tight tracking-[-0.045em] text-vermilion">
                      {formatDumpTimestamp(latestDatedTwin.timestamp)}
                    </span>
                  )}
                </h2>
                <dl>
                  <div className="mt-5 flex flex-wrap items-baseline gap-x-3 text-sm">
                    <dt className="text-muted-foreground">Download size</dt>
                    <dd className="font-medium tabular-nums">{formatDumpSize(latestDump.size_bytes)}</dd>
                  </div>
                  <div className="mt-1 flex flex-wrap items-center gap-x-3 text-sm">
                    <dt className="text-muted-foreground">SHA256 hash</dt>
                    <dd className="flex min-w-0 items-center gap-1">
                      <span className="truncate font-mono text-[13px]" title={latestDump.sha256 ?? undefined}>
                        {formatSha256(latestDump.sha256)}
                      </span>
                      <CopyButton
                        value={latestDump.sha256 ?? ""}
                        disabled={!latestDump.sha256}
                        label="Copy SHA256"
                      />
                    </dd>
                  </div>
                </dl>
              </div>
              <LatestActions dump={latestDump} onCopied={trackCopy("wget_latest")} />
            </div>
          ) : (
            <p className="text-sm text-muted-foreground">No dumps found.</p>
          )}
        </section>

        <section aria-labelledby="bulk-history-heading">
          <SectionHeader
            id="bulk-history-heading"
            title="Available Downloads"
            description="Database dumps hosted on Cloudflare, sorted by date (newest first)"
          />

          {loading ? (
            // Two placeholder rows shaped like the loaded table (lg) and list
            // (below lg). Exact for two dated dumps; with more, the extra rows
            // appear farther down the page.
            <div role="status" aria-live="polite">
              <span className="sr-only">Loading dumps...</span>
              <div aria-hidden="true" className="mt-5 hidden border-y border-border lg:block">
                <div className="h-12 border-b border-border" />
                {[0, 1].map((row) => (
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
                {[0, 1].map((row) => (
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
          ) : error ? (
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
            <SectionHeader id="bulk-about-heading" title="About the SQL Dump" />
            <p className="mt-4 text-sm leading-relaxed prose-copy">
              The database dumps are in MariaDB SQL format. For installation, setup,
              and usage instructions, visit the{" "}
              <ExternalLink href="https://mariadb.org/documentation/">
                MariaDB Documentation
              </ExternalLink>
              . For a table-by-table reference of what the dump contains, see the{" "}
              <ExternalLink href={`${docsUrl}/docs/guides/bulk-data-schema`}>
                Bulk Data Schema guide
              </ExternalLink>
              ; column-level documentation and an interactive ER diagram are on{" "}
              <ExternalLink href="https://dbdocs.io/nmbogdan/Pandects">dbdocs.io</ExternalLink>
              . Schema and data changes between releases are listed in the{" "}
              <ExternalLink href={`${docsUrl}/docs/guides/changelog`}>Changelog</ExternalLink>
              , which records the SHA256 of the dump each change shipped in.
            </p>
          </section>
        </div>
      </div>
    </PageShell>
  );
}
