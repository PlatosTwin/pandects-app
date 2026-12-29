import type { QueryClient, QueryKey } from "@tanstack/react-query";
import type { Favorite } from "./favorites-api";
import { favoriteKeys } from "./favorites-query-keys";

// A reconnect can start a read before a write finishes. Patch only a
// complete list. Restart an initial load so it includes the change.
export function updateFavoriteList<T>(
  client: QueryClient,
  queryKey: QueryKey,
  update: (items: T[]) => T[],
) {
  const list = { queryKey, exact: true };
  if (client.getQueryData(queryKey) === undefined) {
    void client.resetQueries({ ...list, type: "active" });
    return;
  }
  void client.cancelQueries(list);
  client.setQueryData<T[]>(queryKey, (items) => items && update(items));
}

// A save can finish on another page. Update every copy of this row and
// restart any first read that could still return the old version.
export function updateFavoriteInLists(
  client: QueryClient,
  userId: string,
  favorite: Favorite,
  change: Pick<Favorite, "note" | "updated_at"> | Pick<Favorite, "tags"> | null,
) {
  const list = favoriteKeys.list(userId);
  for (const [key, rows] of client.getQueriesData<Favorite[]>({ queryKey: list })) {
    if (rows) {
      if (!rows.some(row => row.id === favorite.id)) continue;
    } else {
      const [type, agreement] = key.slice(list.length);
      if (type && type !== favorite.item_type) continue;
      if (agreement && agreement !== favorite.agreement_uuid) continue;
    }
    updateFavoriteList<Favorite>(client, key, items => change === null
      ? items.filter(item => item.id !== favorite.id)
      : items.map(item => item.id === favorite.id ? { ...item, ...change } : item),
    );
  }
}
