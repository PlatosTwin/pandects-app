import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useCallback, useId, useSyncExternalStore } from "react";
import { useFavorites, type NoteDraft, type NoteDraftStore } from "@/contexts/FavoritesContext";
import { toast } from "@/hooks/use-toast";
import { isApiError } from "@/lib/api/client";
import { patchFavorite, type Favorite } from "@/lib/favorites-api";
import { restoreFocus } from "@/lib/restore-focus";
import { noteConflict } from "./helpers";
import { showRemovedNote } from "./show-removed-note";
import { updateFavoriteInLists } from "./update-favorite-in-lists";

export function updateNoteDraft(store: NoteDraftStore, id: string, next?: NoteDraft) {
  if (next) store.items.set(id, next);
  else store.items.delete(id);
  store.listeners.forEach(notify => notify());
}

/** The server's reason when it refuses a text that is too long, or an account that is full. */
export function refusalReason(error: unknown): string | undefined {
  return isApiError(error) && (error.status === 400 || error.status === 409) ? error.serverMessage : undefined;
}

/** A failed save can still have reached the server, unless the server refused it. */
export function noteAfterFailure(pending: NoteDraft, error: unknown, note: string | null): NoteDraft {
  const refused = isApiError(error) && error.status >= 400 && error.status < 500;
  const removed = isApiError(error) && error.status === 404;
  return {
    ...pending,
    sent: refused ? pending.sent : note,
    status: removed ? "removed" : "failed",
    message: refusalReason(error),
  };
}

/** One entry for each mounted editor. It shows by itself why its note is not saved. */
const editors = new Set<{ favoriteId: string }>();

/** Say that a note was not saved, when the person has left the page that would show it. */
export function warnUnsavedNote(store: NoteDraftStore, id: string) {
  const draft = store.items.get(id);
  if (!draft || store.paused || [...editors].some(({ favoriteId }) => favoriteId === id)) return;
  if (draft.status === "removed") return showRemovedNote(store, draft.text);
  toast({
    title: "Couldn’t save your note",
    description: "Your text is still there. Open the note again to save it.",
    variant: "destructive",
  });
}

/**
 * Call this with the rows that a new read of a list returned. Another session
 * can have removed an item, and its editor goes away with its row. Give the
 * person the typed text that only that editor had.
 */
export function returnNotesOfRemoved(store: NoteDraftStore, shown: Favorite[] | undefined, rows: Favorite[]) {
  if (!shown || store.paused) return;
  const left = new Set(rows.map(({ id }) => id));
  for (const { id } of shown) {
    const draft = store.items.get(id);
    if (!draft || left.has(id)) continue;
    updateNoteDraft(store, id);
    if (draft.text.trim() && draft.text !== (draft.base ?? "")) showRemovedNote(store, draft.text);
  }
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
    const mounted = { favoriteId };
    editors.add(mounted);
    noteDrafts.listeners.add(notify);
    return () => {
      editors.delete(mounted);
      noteDrafts.listeners.delete(notify);
    };
  }, [noteDrafts, favoriteId]);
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
      update(saved
        ? { ...pending, base: saved.note, sent: undefined, status: "conflict" }
        : noteAfterFailure(pending, error, pending.text.trim() || null));
      warnUnsavedNote(noteDrafts, favoriteId);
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
        status: open?.status === "conflict" || open?.status === "removed" ? open.status : "editing",
      });
    },
    cancel: () => {
      if (current()?.status === "removed") updateFavoriteInLists(client, userId, fav, null);
      close();
    },
    save: () => {
      if (!draft || current() !== draft || draft.status === "saving" || draft.status === "removed") return;
      const pending: NoteDraft = { ...draft, status: "saving" };
      update(pending);
      save.mutate(pending);
    },
  };
}
