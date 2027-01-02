/**
 * React Query hooks for the dataset pages: Agreement Index (overview charts),
 * Leaderboards, Trends & Analyses, and Bulk Data dumps.
 */
import { useEffect } from "react";
import { useQuery, type UseQueryResult } from "@tanstack/react-query";
import type {
  AgreementDealTypeSummaryResponse,
  AgreementStatusSummaryResponse,
  AgreementTrendsResponse,
  ChangelogResponse,
  CounselLeaderboardResponse,
  DumpInfo,
} from "@shared/insights";
import { trackEvent } from "@/lib/analytics";
import { apiGet, errorMessage, isApiError } from "@/lib/api/client";
import { parseDumpTimestamp } from "@/lib/dump-timestamp";
import { logger } from "@/lib/logger";
import { published, publishedDumps } from "@/lib/published-release";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";

/** Aggregates rebuilt at most daily: reuse them across navigations. */
const AGGREGATE_STALE_TIME_MS = 5 * 60 * 1000;
const AGGREGATE_GC_TIME_MS = 30 * 60 * 1000;

function queryError(error: unknown, fallback: string): string | null {
  return error ? errorMessage(error, fallback) : null;
}

/** An answer without one of `lists` fails, so the page shows its built-in figures or an error. */
function useAggregateQuery<T>(
  queryKey: readonly unknown[],
  path: string,
  lists: string[],
  enabled = true,
) {
  return useQuery({
    queryKey,
    queryFn: async ({ signal }) => {
      const data = await apiGet<T>(path, undefined, { signal });
      for (const list of lists) {
        const value = list.split(".").reduce<unknown>((part, key) => (part as Record<string, unknown> | null)?.[key], data);
        if (!Array.isArray(value)) throw new Error("incomplete_response");
      }
      return data;
    },
    enabled: enabled && !IS_SERVER_RENDER,
    staleTime: AGGREGATE_STALE_TIME_MS,
    gcTime: AGGREGATE_GC_TIME_MS,
  });
}

function aggregateResult<T>(query: UseQueryResult<T>, errorFallback: string) {
  return {
    data: query.data ?? null,
    error: queryError(query.error, errorFallback),
    /** The raw ApiError, so ErrorState can map its status. */
    apiError: query.error ?? null,
    refetch: query.refetch,
  };
}

/*
 * A query that has not started counts as loading, so the prerendered HTML holds
 * the same skeleton as the browser's first render. The deal-types panel is the
 * exception: it starts only near the viewport, on both sides.
 */

/** Processing-status chart data (`v1/agreements-status-summary`). */
export function useAgreementStatusSummary() {
  const query = useAggregateQuery<AgreementStatusSummaryResponse>(
    keys.agreements.statusSummary,
    "v1/agreements-status-summary",
    ["years"],
  );
  return {
    ...aggregateResult(query, "Unable to load staging summary."),
    isLoading: query.isPending,
  };
}

/** Deal-type chart data (`v1/agreements-deal-types-summary`); fetched once `enabled`. */
export function useAgreementDealTypesSummary({ enabled = true }: { enabled?: boolean } = {}) {
  const query = useAggregateQuery<AgreementDealTypeSummaryResponse>(
    keys.agreements.dealTypesSummary,
    "v1/agreements-deal-types-summary",
    ["years"],
    enabled,
  );
  return {
    ...aggregateResult(query, "Unable to load deal type summary."),
    isLoading: query.isPending && query.fetchStatus !== "idle",
    isLoaded: query.isSuccess,
  };
}

/** `v1/counsel-leaderboards`. Cached for back-navigation. */
export function useCounselLeaderboards() {
  const query = useAggregateQuery<CounselLeaderboardResponse>(
    keys.counselLeaderboards,
    "v1/counsel-leaderboards",
    ["buy_side", "sell_side"].flatMap((side) =>
      ["annual", "top_by_count", "top_by_value"].map((list) => `${side}.${list}`)),
  );
  return {
    ...aggregateResult(query, "Unable to load counsel leaderboards."),
    isLoading: query.isPending,
  };
}

/** `v1/agreement-trends`. Cached for back-navigation. */
export function useAgreementTrends() {
  const query = useAggregateQuery<AgreementTrendsResponse>(
    keys.agreements.trends,
    "v1/agreement-trends",
    [
      "ownership.mix_by_year",
      "ownership.deal_size_by_year",
      "ownership.buyer_type_matrix",
      "industries.target_industries_by_year",
      "industries.pairings",
    ],
  );
  return {
    ...aggregateResult(query, "Unable to load trend analyses."),
    isLoading: query.isPending,
  };
}

/** With a built-in snapshot, the answer lists only the releases that are newer. */
export function useChangelog() {
  const since = published?.releases[0].version;
  return useAggregateQuery<ChangelogResponse>(
    since ? [...keys.changelog, since] : keys.changelog,
    since ? `v1/changelog?since=${since}` : "v1/changelog",
    ["releases"],
  );
}

export interface DumpsData {
  /** "latest" first, then newest first. */
  dumps: DumpInfo[];
  latestSha256: string | null;
  latestSqlUrl: string | null;
}

/** Sort key: "latest" first, then dated versions newest first, then the rest in API order. */
function dumpRank(dump: DumpInfo): number {
  if (dump.timestamp === "latest") return Number.POSITIVE_INFINITY;
  return parseDumpTimestamp(dump.timestamp) ?? Number.NEGATIVE_INFINITY;
}

export function organizeDumps(data: DumpInfo[]): DumpsData {
  const latest = data.find((dump) => dump.timestamp === "latest");
  // A cached listing can include dated SQL before the checksum and manifest arrive.
  const downloads = data.filter((dump) =>
    !dump.timestamp.startsWith("public_") || (dump.sql && dump.sha256_url && dump.manifest),
  );
  // Array.prototype.sort is stable, so equal ranks keep API order.
  const dumps = downloads.sort((a, b) => {
    const ra = dumpRank(a);
    const rb = dumpRank(b);
    return ra === rb ? 0 : rb > ra ? 1 : -1;
  });
  return {
    dumps,
    latestSha256: latest?.sha256 || null,
    latestSqlUrl: latest?.sql || null,
  };
}

const EMPTY_DUMPS: DumpsData = { dumps: [], latestSha256: null, latestSqlUrl: null };

/** Bulk-data dump listing (`v1/dumps`). */
export function useDumps() {
  const query = useQuery({
    queryKey: keys.dumps,
    queryFn: ({ signal }) => apiGet<DumpInfo[]>("v1/dumps", undefined, { signal }),
    enabled: !IS_SERVER_RENDER,
    placeholderData: publishedDumps,
    select: organizeDumps,
  });

  useEffect(() => {
    const error = query.error;
    if (!error) return;
    logger.error("Error fetching dumps:", error);
    // One event per failure: HTTP errors carry their status, the rest a kind.
    if (isApiError(error) && !error.isNetworkError) {
      trackEvent("api_error", {
        endpoint: "v1/dumps",
        status: error.status,
        status_text: error.statusText,
      });
      return;
    }
    trackEvent("api_error", {
      endpoint: "v1/dumps",
      kind: isApiError(error) && error.isNetworkError ? "network" : "unknown",
    });
  }, [query.error]);

  return {
    ...(query.data ?? EMPTY_DUMPS),
    isLoading: query.isPending || (query.isFetching && query.isError),
    /** The list built into the page, until the first answer. */
    isPlaceholder: query.isPlaceholderData,
    error: queryError(query.error, "Failed to load dumps"),
    /** The raw ApiError, so ErrorState can map its status. */
    apiError: query.error ?? null,
    refetch: query.refetch,
  };
}
