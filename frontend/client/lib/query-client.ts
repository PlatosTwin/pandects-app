import { QueryClient } from "@tanstack/react-query";

/**
 * True when the hook is currently running on a server renderer (e.g. the
 * prerender pipeline). All `useQuery` callers should gate `enabled` on this:
 * during SSR the QueryClient is fresh per `renderPage()` call and any data
 * fetched is discarded, so a real network round-trip is wasted work — and
 * historically has hung the build when the upstream API is slow.
 *
 * A query switched off this way is `isPending` but not `isLoading`, while the
 * browser's first render is both. A prerendered page must take its loading
 * state from `isPending`, or its HTML will not match and hydration fails.
 */
export const IS_SERVER_RENDER = typeof window === "undefined";

/**
 * Creates a configured QueryClient.
 *
 * Defaults:
 * - no automatic refetch on window focus
 * - one retry on failure
 * - 30s default staleTime so flipping between routes doesn't immediately refetch
 *
 * Per-query overrides should set staleTime explicitly when the data is known
 * to be long-lived (filter options, taxonomy) or short-lived (search results).
 */
export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        refetchOnWindowFocus: false,
        retry: 1,
        staleTime: 30_000,
      },
      mutations: {
        retry: 0,
      },
    },
  });
}
