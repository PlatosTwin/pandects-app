import { useCallback, useEffect, useState } from "react";
import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "@/hooks/use-toast";
import { errorMessage } from "@/lib/api/client";
import { fetchUsage, listApiKeys } from "@/lib/auth-api";
import type { UsagePeriod } from "@/lib/auth-types";
import { isAuthWakeupError, withAuthWakeRetry } from "@/lib/auth-wake";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";

/**
 * Refetch when the tab comes back into view, but not again within this window
 * (the page used to throttle its own focus listener to the same 1.2 s).
 */
const ACCOUNT_STALE_MS = 1200;

/** Toast a failed first load once per failure. A failed background refetch only shows in the card. */
function useFirstLoadErrorToast(error: Error | null, hasData: boolean, title: string) {
  useEffect(() => {
    if (!error || hasData || isAuthWakeupError(error)) return;
    toast({ title, description: String(error) });
  }, [error, hasData, title]);
}

/**
 * API keys and usage for the signed-in user. Usage loads after the keys, for
 * the chosen range and key; a key that no longer exists falls back to "all".
 */
export function useAccountData({
  userId,
  period,
  keyFilter,
}: {
  userId: string | null;
  period: UsagePeriod;
  keyFilter: string;
}) {
  const queryClient = useQueryClient();
  const [wakePending, setWakePending] = useState(false);
  const enabled = userId !== null && !IS_SERVER_RENDER;

  const runWithWake = useCallback(async <T,>(run: () => Promise<T>): Promise<T> => {
    try {
      return await withAuthWakeRetry(async () => {
        try {
          return await run();
        } catch (error) {
          if (isAuthWakeupError(error)) setWakePending(true);
          throw error;
        }
      });
    } finally {
      setWakePending(false);
    }
  }, []);

  const apiKeysQuery = useQuery({
    queryKey: keys.account.apiKeys(userId),
    queryFn: async () => (await runWithWake(listApiKeys)).keys,
    enabled,
    retry: false,
    staleTime: ACCOUNT_STALE_MS,
    refetchOnWindowFocus: true,
  });
  const apiKeys = enabled ? apiKeysQuery.data : undefined;

  const usageKeyFilter =
    keyFilter === "all" || (apiKeys ?? []).some((key) => key.id === keyFilter)
      ? keyFilter
      : "all";

  const usageQuery = useQuery({
    queryKey: keys.account.usage(userId, period, usageKeyFilter),
    queryFn: () =>
      runWithWake(() =>
        fetchUsage({
          period,
          apiKeyId: usageKeyFilter === "all" ? undefined : usageKeyFilter,
        }),
      ),
    enabled: enabled && apiKeys !== undefined,
    retry: false,
    staleTime: ACCOUNT_STALE_MS,
    refetchOnWindowFocus: true,
    placeholderData: keepPreviousData,
  });
  const usage = enabled ? usageQuery.data : undefined;

  useFirstLoadErrorToast(apiKeysQuery.error, apiKeysQuery.data !== undefined, "Failed to load account");
  useFirstLoadErrorToast(usageQuery.error, usageQuery.data !== undefined, "Failed to load usage");

  /** Refetch keys and usage; rejects when either request fails. */
  const reload = useCallback(async () => {
    await queryClient.refetchQueries(
      { queryKey: keys.account.all(userId), type: "active" },
      { throwOnError: true },
    );
  }, [queryClient, userId]);

  /** Refetch after a change; a failure shows in the card, not as a rejection. */
  const invalidate = useCallback(
    () => queryClient.invalidateQueries({ queryKey: keys.account.all(userId) }),
    [queryClient, userId],
  );

  const error = enabled ? (apiKeysQuery.error ?? usageQuery.error) : null;
  const loaded = apiKeys !== undefined && usage !== undefined;

  return {
    apiKeys: apiKeys ?? [],
    usageByDay: usage?.by_day ?? [],
    usageTotal: usage?.total ?? 0,
    usageKeyFilter,
    loaded,
    loading: enabled && apiKeysQuery.isPending && apiKeysQuery.isFetching,
    error: error ? errorMessage(error, String(error)) : null,
    wakePending,
    reload,
    invalidate,
  };
}
