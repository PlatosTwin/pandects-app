import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useCallback, useId, useSyncExternalStore } from "react";
import { useFavorites, type NoteDraft, type NoteDraftStore } from "@/contexts/FavoritesContext";
import { patchFavorite, type Favorite } from "@/lib/favorites-api";
import { noteConflict, restoreFocus } from "./helpers";
import { updateFavoriteInLists } from "./update-favorite-in-lists";

export function updateNoteDraft(store: NoteDraftStore, id: string, next?: NoteDraft) {
  if (next) store.items.set(id, next);
  else store.items.delete(id);
  store.listeners.forEach(notify => notify());
}

/** Save over the note that the draft started from, or over this tab's own earlier save whose answer was lost. */
export async function patchNote(
  id: string,
  patch: Partial<Pick<Favorite, "note" | "project_id">>,
  { base, sent }: NoteDraft,
) {
  try {
    return await patchFavorite(id, { ...patch, base_note: base });
  } catch (error) {
    if (sent === undefined || noteConflict(error)?.note !== sent) throw error;
    return patchFavorite(id, { ...patch, base_note: sent });
  }
}

// A passage can have several editors (a pin, a bookmark and each clause group).
// Keep one draft per favorite until save, cancel or an account change. Only
// the editors for this item need to render on each keystroke.
export function useNoteDraft(userId: string, fav: Favorite) {
  const favoriteId = fav.id;
  const client = useQueryClient();
  const { noteDrafts } = useFavorites();
  const editor = useId();
  const subscribe = useCallback((notify: () => void) => {
    noteDrafts.listeners.add(notify);
    return () => { noteDrafts.listeners.delete(notify); };
  }, [noteDrafts]);
  const current = () => noteDrafts.items.get(favoriteId);
  const draft = useSyncExternalStore(subscribe, current, () => undefined);
  const update = (next?: NoteDraft) => updateNoteDraft(noteDrafts, favoriteId, next);
  const close = () => {
    update();
    restoreFocus(() => document.getElementById(editor));
  };
  const save = useMutation({
    gcTime: 0,
    networkMode: "always",
    mutationFn: (pending: NoteDraft) => patchNote(favoriteId, { note: pending.text.trim() || null }, pending),
    onSuccess: ({ favorite }, pending) => {
      updateFavoriteInLists(client, userId, fav, { note: favorite.note, updated_at: favorite.updated_at });
      if (current() === pending) close();
    },
    onError: (error, pending) => {
      const saved = noteConflict(error);
      if (saved) updateFavoriteInLists(client, userId, fav, { note: saved.note, updated_at: saved.updated_at });
      if (current() !== pending) return;
      // Keep the text. The next save replaces the note that the message shows.
      const sent = pending.text.trim() || null;
      update(saved ? { ...pending, base: saved.note, status: "conflict" } : { ...pending, sent, status: "failed" });
    },
  });

  return {
    draft,
    /** The id of the button that opens this editor. It gets focus when the editor closes. */
    openerId: editor,
    autoFocus: draft?.editor === editor,
    saving: draft?.status === "saving",
    edit: (text: string) => {
      const open = current();
      update({
        text,
        editor,
        base: open ? open.base : fav.note,
        sent: open?.sent,
        status: open?.status === "conflict" ? "conflict" : "editing",
      });
    },
    cancel: close,
    save: () => {
      if (!draft || current() !== draft || draft.status === "saving") return;
      const pending: NoteDraft = { ...draft, status: "saving" };
      update(pending);
      save.mutate(pending);
    },
  };
}
