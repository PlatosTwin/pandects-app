import type { QueryClient, QueryKey } from "@tanstack/react-query";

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
