import { useEffect } from "react";
import { useQuery } from "@tanstack/react-query";
import type { Agreement } from "@shared/agreement";
import type {
  AgreementSectionIndexItem,
  AgreementSectionIndexResponse,
} from "@shared/transactions";
import { ApiError, apiGet, errorMessage } from "@/lib/api/client";
import type { ReaderIndex } from "@/lib/reader-index";
import { logger } from "@/lib/logger";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";

const AGREEMENT_STALE_TIME_MS = 5 * 60 * 1000;

export function fetchAgreement(
  agreementUuid: string,
  focusSectionUuid?: string | null,
  signal?: AbortSignal,
): Promise<Agreement> {
  return apiGet<Agreement>(
    `v1/agreements/${encodeURIComponent(agreementUuid)}`,
    {
      include_sources: true,
      ...(focusSectionUuid ? { focus_section_uuid: focusSectionUuid, neighbor_sections: 1 } : {}),
    },
    { signal },
  );
}

/**
 * One agreement (metadata + XML). With `focusSectionUuid` the API also
 * returns the neighbors of that section; each (uuid, focus) pair is cached
 * separately.
 */
export function useAgreementQuery(
  agreementUuid: string | null | undefined,
  focusSectionUuid?: string | null,
) {
  const query = useQuery({
    queryKey: keys.agreement.detail(agreementUuid ?? "", focusSectionUuid),
    meta: { dependsOnAccess: true },
    queryFn: ({ signal }) => fetchAgreement(agreementUuid!, focusSectionUuid, signal),
    enabled: !IS_SERVER_RENDER && Boolean(agreementUuid),
    staleTime: AGREEMENT_STALE_TIME_MS,
    // Offline, fail and say so. By default the query waits and looks like slow loading.
    networkMode: "always",
    refetchOnReconnect: true,
  });

  useEffect(() => {
    if (query.error) logger.error("Failed to fetch agreement:", query.error);
  }, [query.error]);

  return {
    agreement: query.data ?? null,
    // True until the first response for this (uuid, focus) arrives.
    isLoading: query.isPending,
    query,
  };
}

const EMPTY_SECTION_INDEX: AgreementSectionIndexItem[] = [];

/**
 * The agreement's section index (`v1/agreements/<uuid>/sections`), used for
 * the reader's table of contents and section-type filter.
 */
export function useAgreementSections(agreementUuid: string | null | undefined) {
  const query = useQuery({
    queryKey: keys.agreement.sections(agreementUuid ?? ""),
    queryFn: ({ signal }) =>
      apiGet<AgreementSectionIndexResponse>(
        `v1/agreements/${encodeURIComponent(agreementUuid!)}/sections`,
        undefined,
        { signal },
      ),
    enabled: !IS_SERVER_RENDER && Boolean(agreementUuid),
    staleTime: AGREEMENT_STALE_TIME_MS,
  });

  useEffect(() => {
    if (query.error) logger.error("Failed to fetch agreement sections index:", query.error);
  }, [query.error]);

  return {
    sections: query.data?.results ?? EMPTY_SECTION_INDEX,
    isLoading: query.isPending,
    error: query.error
      ? errorMessage(query.error, "Unable to load agreement sections.")
      : null,
    query,
  };
}

/**
 * The smart-reader index for the XML `useAgreementQuery` returns with the same
 * focus (`v1/agreements/<uuid>/reader-index`). Resolves to null when the
 * agreement has no index (404), so the reader falls back to plain text.
 */
export function useReaderIndex(
  agreementUuid: string | null | undefined,
  focusSectionUuid: string | null | undefined,
) {
  const query = useQuery({
    queryKey: keys.agreement.readerIndex(agreementUuid ?? "", focusSectionUuid),
    meta: { dependsOnAccess: true },
    queryFn: async ({ signal }) => {
      try {
        return await apiGet<ReaderIndex>(
          `v1/agreements/${encodeURIComponent(agreementUuid!)}/reader-index`,
          focusSectionUuid
            ? { focus_section_uuid: focusSectionUuid, neighbor_sections: 1 }
            : undefined,
          { signal },
        );
      } catch (error) {
        if (error instanceof ApiError && error.status === 404) return null;
        throw error;
      }
    },
    enabled: !IS_SERVER_RENDER && Boolean(agreementUuid),
    staleTime: AGREEMENT_STALE_TIME_MS,
    retry: 1,
  });

  useEffect(() => {
    if (query.error) logger.warn("Reader index unavailable:", query.error);
  }, [query.error]);

  return query.data ?? null;
}
