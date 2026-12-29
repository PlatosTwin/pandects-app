import { useQuery } from "@tanstack/react-query";
import type { TransactionChartResponse } from "@shared/transaction-chart";
import { useAuth } from "@/hooks/use-auth";
import { ApiError, apiGet } from "@/lib/api/client";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";

const STALE_TIME_MS = 30 * 60 * 1000;

/**
 * The stored structure chart of one agreement. Resolves to null when the
 * endpoint is switched off or the agreement is unknown (404), so callers
 * treat "no chart" and "feature off" the same way.
 */
export function useTransactionChart(
  agreementUuid: string | null | undefined,
  enabled: boolean,
) {
  // A signed-out reader gets a preview, so the answer depends on who asks:
  // wait until that is known, and keep one cache entry for each.
  const { status } = useAuth();
  const signedIn = status === "authenticated";
  return useQuery({
    queryKey: keys.agreement.transactionChart(agreementUuid ?? "", signedIn),
    queryFn: async ({ signal }) => {
      try {
        return await apiGet<TransactionChartResponse>(
          `v1/agreements/${encodeURIComponent(agreementUuid!)}/transaction-chart`,
          undefined,
          { signal },
        );
      } catch (error) {
        if (error instanceof ApiError && error.status === 404) return null;
        throw error;
      }
    },
    enabled:
      !IS_SERVER_RENDER &&
      enabled &&
      Boolean(agreementUuid) &&
      (signedIn || status === "anonymous"),
    meta: { dependsOnAccess: true },
    staleTime: STALE_TIME_MS,
    retry: false,
  });
}
