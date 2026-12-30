import { useCallback, useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "@/hooks/use-toast";
import { errorMessage } from "@/lib/api/client";
import { fetchUsage, listApiKeys } from "@/lib/auth-api";
import type { UsagePeriod } from "@/lib/auth-types";
import { isAuthWakeupError, withAuthWakeRetry } from "@/lib/auth-wake";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";

/** A focus or visibility refresh is skipped when the keys loaded this recently. */
const FOCUS_REFRESH_THROTTLE_MS = 1200;

type ApiKeyList = Awaited<ReturnType<typeof listApiKeys>>["keys"];

/** The chosen key, or "all" when that key is no longer in the list. */
function usableKeyFilter(keyFilter: string, apiKeys: ApiKeyList | undefined): string {
  return keyFilter === "all" || (apiKeys ?? []).some((key) => key.id === keyFilter)
    ? keyFilter
    : "all";
}

/**
 * Toast once when the first load fails. Refetches that keep failing before any
 * data arrives stay silent; the card shows the error. Data resets the guard.
 */
function useFirstLoadErrorToast(error: Error | null, hasData: boolean, title: string) {
  const toasted = useRef(false);
  useEffect(() => {
    if (hasData) {
      toasted.current = false;
      return;
    }
    if (!error || toasted.current || isAuthWakeupError(error)) return;
    toasted.current = true;
    toast({ title, description: errorMessage(error, "Please try again.") });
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

  const loadKeys = useCallback(
    async () => (await runWithWake(listApiKeys)).keys,
    [runWithWake],
  );
  const loadUsage = useCallback(
    (usagePeriod: UsagePeriod, keyId: string) =>
      runWithWake(() =>
        fetchUsage({ period: usagePeriod, apiKeyId: keyId === "all" ? undefined : keyId }),
      ),
    [runWithWake],
  );

  const apiKeysQuery = useQuery({
    queryKey: keys.account.apiKeys(userId),
    queryFn: loadKeys,
    enabled,
    // Load fresh on every visit, as the page always has: nothing is kept
    // after the page closes.
    staleTime: 0,
    gcTime: 0,
    retry: false,
    refetchOnWindowFocus: false,
  });
  const apiKeys = enabled ? apiKeysQuery.data : undefined;
  const usageKeyFilter = usableKeyFilter(keyFilter, apiKeys);

  const usageQuery = useQuery({
    queryKey: keys.account.usage(userId, period, usageKeyFilter),
    queryFn: () => loadUsage(period, usageKeyFilter),
    enabled: enabled && apiKeys !== undefined,
    staleTime: 0,
    gcTime: 0,
    retry: false,
    refetchOnWindowFocus: false,
  });
  const usage = enabled ? usageQuery.data : undefined;

  useFirstLoadErrorToast(apiKeysQuery.error, apiKeysQuery.data !== undefined, "Failed to load account");
  useFirstLoadErrorToast(usageQuery.error, usageQuery.data !== undefined, "Failed to load usage");

  /**
   * Refetch the keys, then usage for the chosen key (or "all" if it is gone),
   * so usage is never asked for a deleted key. Rejects when either fails.
   */
  const reload = useCallback(async () => {
    const freshKeys = await queryClient.fetchQuery({
      queryKey: keys.account.apiKeys(userId),
      queryFn: loadKeys,
      staleTime: 0,
      gcTime: 0,
      retry: false,
    });
    const keyId = usableKeyFilter(keyFilter, freshKeys);
    await queryClient.fetchQuery({
      queryKey: keys.account.usage(userId, period, keyId),
      queryFn: () => loadUsage(period, keyId),
      staleTime: 0,
      gcTime: 0,
      retry: false,
    });
  }, [keyFilter, loadKeys, loadUsage, period, queryClient, userId]);

  /** A failed refresh leaves the last successful response available. */
  const invalidate = useCallback(() => reload().catch(() => undefined), [reload]);

  // A successful write invalidates even the last confirmed list. Reset cancels
  // older reads and leaves the list unavailable if the new read fails.
  const reloadAfterKeyChange = useCallback(async () => {
    const queryKey = keys.account.apiKeys(userId);
    await queryClient.resetQueries({ queryKey, exact: true });
    const freshKeys = queryClient.getQueryData<ApiKeyList>(queryKey);
    if (!freshKeys) return;
    await queryClient.invalidateQueries(
      { queryKey: keys.account.usage(userId, period, usableKeyFilter(keyFilter, freshKeys)) },
      { cancelRefetch: false },
    );
  }, [keyFilter, period, queryClient, userId]);

  // Refresh when the user comes back to the tab or window, at most once per
  // throttle window; a request already in flight is reused.
  useEffect(() => {
    if (!enabled) return;
    const refreshIfVisible = () => {
      if (document.visibilityState !== "visible") return;
      const loadedAt = queryClient.getQueryState(keys.account.apiKeys(userId))?.dataUpdatedAt ?? 0;
      if (Date.now() - loadedAt < FOCUS_REFRESH_THROTTLE_MS) return;
      void invalidate();
    };
    window.addEventListener("focus", refreshIfVisible);
    document.addEventListener("visibilitychange", refreshIfVisible);
    return () => {
      window.removeEventListener("focus", refreshIfVisible);
      document.removeEventListener("visibilitychange", refreshIfVisible);
    };
  }, [enabled, invalidate, queryClient, userId]);

  const error = enabled ? (apiKeysQuery.error ?? usageQuery.error) : null;
  const loaded = apiKeys !== undefined && usage !== undefined;

  return {
    apiKeys: apiKeys ?? [],
    keysLoaded: apiKeys !== undefined,
    keysError: apiKeysQuery.error ? errorMessage(apiKeysQuery.error, String(apiKeysQuery.error)) : null,
    usageByDay: usage?.by_day ?? [],
    usageTotal: usage?.total ?? 0,
    usageKeyFilter,
    loaded,
    loading: enabled && apiKeysQuery.isPending && apiKeysQuery.isFetching,
    error: error ? errorMessage(error, errorMessage(error, "Please try again.")) : null,
    wakePending,
    reload,
    invalidate,
    reloadAfterKeyChange,
  };
}
