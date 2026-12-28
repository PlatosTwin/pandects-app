import { apiGet } from "@/lib/api/client";
import { toast } from "@/hooks/use-toast";
import type { SearchAccessTier, SearchPageResponse } from "@/hooks/use-search";
import { displayableTotal } from "@/lib/search-count";
import { formatCount } from "@/lib/format-utils";

/** Page size requested while exporting; the API clamps it to the caller's tier max. */
export const CSV_EXPORT_PAGE_SIZE = 100;
/** Upper bound on rows in one export, so "all results" never fans out unbounded. */
export const CSV_EXPORT_MAX_ROWS = 2000;
/** Upper bound on requests in one export (anonymous pages are only 10 rows). */
export const CSV_EXPORT_MAX_PAGES = 20;

export function csvExportLimit(isAnonymous: boolean): number {
  const pageSize = isAnonymous ? 10 : CSV_EXPORT_PAGE_SIZE;
  return Math.min(CSV_EXPORT_MAX_ROWS, CSV_EXPORT_MAX_PAGES * pageSize);
}

interface CsvExportSource<TRow> {
  tier: SearchAccessTier;
  dumpHash?: string;
  exactTotal?: number;
  getResultId: (row: TRow) => string;
}

class CsvResultsChangedError extends Error {}

export interface CsvExportRows<TRow> {
  rows: TRow[];
  totalCount: number | null;
  totalCountIsApproximate: boolean;
  truncated: boolean;
}

/**
 * Page through a search endpoint for CSV export.
 *
 * `query` is the committed (submitted) search query string; its page and
 * page_size are replaced on each request. Stops at the last page or at the
 * row/page caps, and reports whether the export is partial.
 */
export async function fetchAllPagesForCsv<TRow>(
  endpoint: string,
  query: string,
  source: CsvExportSource<TRow>,
): Promise<CsvExportRows<TRow>> {
  const rows: TRow[] = [];
  const seen = new Set<string>();
  let exactTotal = source.exactTotal;
  let estimate: number | null = null;
  let hasNext = true;
  let page = 1;

  while (hasNext && page <= CSV_EXPORT_MAX_PAGES && rows.length < CSV_EXPORT_MAX_ROWS) {
    const params = new URLSearchParams(query);
    params.set("page", String(page));
    params.set("page_size", String(CSV_EXPORT_PAGE_SIZE));
    const body = await apiGet<SearchPageResponse<TRow>>(endpoint, params);
    // A sign-in or sign-out changes the API's page size and therefore its offsets.
    // A release change can shift rows even when offsets stay the same.
    if (
      body.access.tier !== source.tier ||
      body.dump_version?.hash !== source.dumpHash ||
      body.page !== page ||
      (page - 1) * body.page_size !== rows.length ||
      body.results.length === 0 ||
      (body.has_next && body.results.length !== body.page_size)
    ) {
      throw new CsvResultsChangedError("Search pages changed during CSV export.");
    }
    for (const row of body.results) {
      const id = source.getResultId(row);
      if (seen.has(id)) throw new CsvResultsChangedError("Repeated result during CSV export.");
      seen.add(id);
      rows.push(row);
    }
    if (body.total_count_is_approximate) {
      estimate = displayableTotal(body, rows.length);
    } else {
      if (exactTotal !== undefined && body.total_count !== exactTotal) {
        throw new CsvResultsChangedError("Result count changed during CSV export.");
      }
      exactTotal = body.total_count;
    }
    if (exactTotal !== undefined && (body.has_next ? rows.length >= exactTotal : rows.length !== exactTotal)) {
      throw new CsvResultsChangedError("Incomplete result set during CSV export.");
    }
    hasNext = body.has_next;
    page += 1;
  }

  const capped = rows.slice(0, CSV_EXPORT_MAX_ROWS);
  return {
    rows: capped,
    totalCount: exactTotal ?? estimate,
    totalCountIsApproximate: exactTotal === undefined,
    truncated: hasNext || capped.length < rows.length,
  };
}

let exportProgress: ReturnType<typeof toast> | null = null;

/**
 * Run a full CSV fetch with a "preparing" toast, at most one at a time.
 * Returns null when another export is already running.
 */
export async function exportAllPagesForCsv<TRow>(
  endpoint: string,
  query: string,
  source: CsvExportSource<TRow>,
): Promise<CsvExportRows<TRow> | null> {
  if (exportProgress) {
    exportProgress.dismiss();
    exportProgress = toast({
      title: "A CSV export is already running",
      description: "Wait for the previous file to download, then try again.",
      duration: Infinity,
    });
    return null;
  }
  exportProgress = toast({
    title: "Preparing CSV…",
    description: "Fetching results to export.",
    duration: Infinity,
  });
  try {
    return await fetchAllPagesForCsv(endpoint, query, source);
  } finally {
    exportProgress.dismiss();
    exportProgress = null;
  }
}

export const csvEscape = (value: string | number | null | undefined): string => {
  if (value === null || value === undefined || value === "") return "";
  return `"${String(value).replace(/"/g, '""')}"`;
};

/** Save a blob as a file through a temporary link, then revoke its object URL. */
export function downloadBlob(blob: Blob, filename: string): void {
  const link = document.createElement("a");
  const objectUrl = URL.createObjectURL(blob);
  link.href = objectUrl;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 0);
}

/** Build the CSV text and trigger a browser download. */
export function downloadCsvFile(
  filenameStem: string,
  headers: string[],
  lines: string[],
): void {
  const csv = [headers.join(","), ...lines].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  downloadBlob(blob, `${filenameStem}_${new Date().toISOString().split("T")[0]}.csv`);
}

/** Tell the user when an export holds fewer rows than the search matched. */
export function notifyCsvTruncated(
  exported: number,
  total: number | null,
  approximate: boolean,
  isAnonymous: boolean,
): void {
  const totalLabel = total === null || total <= exported
    ? ""
    : ` of ${approximate ? "about " : ""}${formatCount(total)}`;
  const nextStep = isAnonymous
    ? `Sign in to export up to ${formatCount(CSV_EXPORT_MAX_ROWS)} rows.`
    : "Narrow the filters to export the rest.";
  toast({
    title: "Partial CSV export",
    description: `The file holds the first ${formatCount(exported)}${totalLabel} results. ${nextStep}`,
  });
}

export function notifyCsvFailed(error: unknown): void {
  toast({
    variant: "destructive",
    title: "CSV export failed",
    description: error instanceof CsvResultsChangedError
      ? "Your access or search results changed. Run the search again and retry the download."
      : "The results couldn't be fetched. Try again in a moment.",
  });
}
