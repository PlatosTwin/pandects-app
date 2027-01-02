import { useQuery } from "@tanstack/react-query";
import { apiGet, errorMessage } from "@/lib/api/client";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";

import type { AgreementsSummaryResponse } from "@shared/insights";

/** `v1/agreements-summary` (generated from the backend spec). */
export type AgreementSummary = AgreementsSummaryResponse;

/** An answer without its numbers fails, so the page shows its built-in figures or an error. */
async function fetchAgreementSummary(signal?: AbortSignal): Promise<AgreementSummary> {
  const summary = await apiGet<AgreementSummary>("v1/agreements-summary", undefined, { signal });
  // Null is a valid count of processed agreements: the API could not read it.
  const complete = summary?.processed_agreements !== undefined
    && [summary.agreements, summary.sections, summary.pages].every((count) => typeof count === "number");
  if (!complete) throw new Error("incomplete_response");
  return summary;
}

export function useAgreementSummary() {
  const query = useQuery({
    queryKey: keys.agreements.summary,
    queryFn: ({ signal }) => fetchAgreementSummary(signal),
    enabled: !IS_SERVER_RENDER,
    staleTime: 5 * 60 * 1000,
    gcTime: 10 * 60 * 1000,
  });

  return {
    summary: query.data ?? null,
    // `isPending`, not `isLoading`: see IS_SERVER_RENDER.
    isLoading: query.isPending,
    error: query.error
      ? errorMessage(query.error, "Unable to load agreement summary.")
      : null,
  };
}
