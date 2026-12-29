import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useCallback, useId, useSyncExternalStore } from "react";
import { useFavorites, type NoteDraft } from "@/contexts/FavoritesContext";
import { patchFavorite, type Favorite } from "@/lib/favorites-api";
import { keys } from "@/lib/query-keys";
import { cancelFavoriteRefreshes } from "./cancel-favorite-refreshes";

// A passage can have several editors (a pin, a bookmark and each clause group).
// Keep one draft per favorite until save, cancel or an account change. Only
// the editors for this item need to render on each keystroke.
export function useNoteDraft(userId: string, favoriteId: string) {
  const client = useQueryClient();
  const { noteDrafts } = useFavorites();
  const editor = useId();
  const subscribe = useCallback((notify: () => void) => {
    noteDrafts.listeners.add(notify);
    return () => { noteDrafts.listeners.delete(notify); };
  }, [noteDrafts]);
  const current = () => noteDrafts.items.get(favoriteId);
  const draft = useSyncExternalStore(subscribe, current, () => undefined);
  const update = (next?: NoteDraft) => {
    if (next) noteDrafts.items.set(favoriteId, next);
    else noteDrafts.items.delete(favoriteId);
    noteDrafts.listeners.forEach(notify => notify());
  };
  const save = useMutation({
    gcTime: 0,
    networkMode: "always",
    mutationFn: (text: string) => patchFavorite(favoriteId, { note: text.trim() || null }),
    onSuccess: async ({ favorite }) => {
      await cancelFavoriteRefreshes(client, userId, favoriteId);
      // Update this user's lists without undoing concurrent tag or project changes.
      client.setQueriesData<Favorite[]>({ queryKey: keys.favorites.list(userId) }, items =>
        items?.map(item => item.id === favoriteId
          ? { ...item, note: favorite.note, updated_at: favorite.updated_at }
          : item),
      );
      update();
    },
    onError: (_error, text) => update({ text, editor, status: "failed" }),
  });

  return {
    draft,
    autoFocus: draft?.editor === editor,
    saving: draft?.status === "saving",
    edit: (text: string) => update({ text, editor, status: "editing" }),
    cancel: () => update(),
    save: () => {
      if (!draft || current()?.status === "saving") return;
      update({ ...draft, status: "saving" });
      save.mutate(draft.text);
    },
  };
}
