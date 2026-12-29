import type { QueryClient } from "@tanstack/react-query";
import type { Favorite } from "@/lib/favorites-api";
import { keys } from "@/lib/query-keys";

// A reconnect can start a refresh before a write finishes. Only interrupt
// lists we can update in place. Initial loads still need their response.
export function cancelFavoriteRefreshes(client: QueryClient, userId: string, favoriteId: string) {
  return client.cancelQueries({
    queryKey: keys.favorites.list(userId),
    predicate: ({ state }) =>
      Array.isArray(state.data) && state.data.some((item: Favorite) => item.id === favoriteId),
  });
}
