import type { QueryClient } from "@tanstack/react-query";
import { isApiError } from "@/lib/api/client";
import { favoriteKeys } from "@/lib/favorites-query-keys";

const SAVED_LISTS: unknown[] = [favoriteKeys.list(null)[1], favoriteKeys.projects(null)[1], favoriteKeys.tags(null)[1]];

/**
 * Call this after a failed change. A 404 means that another device removed the
 * item, project, or tag. The same change fails again until these lists are read again.
 */
export function refreshSavedIfGone(client: QueryClient, error: unknown) {
  if (!isApiError(error) || error.status !== 404) return;
  void client.invalidateQueries({
    queryKey: favoriteKeys.all,
    predicate: ({ queryKey }) => SAVED_LISTS.includes(queryKey[1]),
  });
}
