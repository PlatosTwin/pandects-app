import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Trash2 } from "lucide-react";
import { useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { ConfirmDeleteDialog } from "@/components/favorites/ConfirmDeleteDialog";
import { Button } from "@/components/ui/button";
import { FocusableButton } from "@/components/ui/focusable-button";
import { CopyButton } from "@/components/ui/copy-button";
import { NoteSaveError } from "@/components/favorites/NoteSaveError";
import { NoteTextarea } from "@/components/favorites/NoteTextarea";
import { useNoteDraft } from "@/components/favorites/use-note-draft";
import { useFavorites } from "@/contexts/FavoritesContext";
import type { Favorite } from "@/lib/favorites-api";
import { besideSavedRow } from "./helpers";
import { updateFavoriteInLists } from "./update-favorite-in-lists";
import { cn } from "@/lib/utils";

export function ExcerptActions({ fav, userId, source, quote, reader = false, pinAction, openAction, onDeleted, pending }: {
  fav: Favorite;
  userId: string;
  source: string;
  quote: string;
  reader?: boolean;
  pinAction?: ReactNode;
  openAction?: ReactNode;
  onDeleted?: () => void;
  /**
   * A note typed before the page knew that the passage was saved. `sent` is the note of this
   * person's own earlier save. `onKept` runs once this editor has the note.
   */
  pending?: { note: string; sent?: string | null; onKept: () => void };
}) {
  const client = useQueryClient();
  const { deleteFavorite } = useFavorites();
  const [confirming, setConfirming] = useState(false);
  const beside = useRef<HTMLElement>(null);
  const note = useNoteDraft(userId, fav);
  // The first read can find a saved passage while the user is typing.
  // Keep both notes for review, unless the saved one is an earlier text of
  // the same note. Only an explicit save changes the favorite.
  const combined = useRef(false);
  useLayoutEffect(() => {
    if (!pending || combined.current || note.saving) return;
    combined.current = true;
    if (pending.note.trim()) {
      const prior = note.draft?.text ?? fav.note;
      note.edit(prior && prior !== pending.sent ? `${prior}\n\n${pending.note}` : pending.note);
    }
    pending.onKept();
  }, [pending, note, fav.note]);
  const remove = useMutation({
    gcTime: 0,
    // Fail offline so the dialog can close instead of queuing a delete.
    networkMode: "always",
    mutationFn: () => {
      beside.current = besideSavedRow(fav.id);
      return deleteFavorite("excerpt", fav.item_uuid, fav.id);
    },
    onSuccess: () => {
      updateFavoriteInLists(client, userId, fav, null);
      setConfirming(false);
      onDeleted?.();
    },
  });

  return (
    <>
      {note.draft ? (
        <form
          className="space-y-2"
          onSubmit={(event) => {
            event.preventDefault();
            note.save();
          }}
        >
          {pending?.note.trim() && (
            <p role="status" className="text-sm">This passage was already saved. Review your note before saving.</p>
          )}
          <NoteTextarea
            autoFocus={note.autoFocus}
            aria-label={`Note for ${source}`}
            value={note.draft.text}
            onSave={note.save}
            saving={note.saving}
            onChange={(event) => note.edit(event.target.value)}
          />
          <NoteSaveError draft={note.draft} />
          <div className="flex gap-2">
            <FocusableButton size="sm" inactive={note.saving || note.draft.status === "removed"}>{note.saving ? "Saving…" : "Save note"}</FocusableButton>
            <Button type="button" variant="ghost" size="sm" disabled={note.saving} onClick={note.cancel}>
              Cancel
            </Button>
          </div>
        </form>
      ) : (
        <>
          {fav.note && (
            <p className={reader
              ? "whitespace-pre-wrap border-l-2 border-vermilion pl-2 text-sm leading-relaxed text-muted-foreground"
              : "border-l-2 border-border pl-2.5 text-sm leading-normal whitespace-pre-wrap text-muted-foreground"}>
              {reader ? <span className="sr-only">Note. </span> : (
                <span className="mr-2 text-xs font-medium text-foreground">Note</span>
              )}
              {fav.note}
            </p>
          )}
          <div className={cn(
            "-ml-2 flex flex-wrap items-center text-sm text-muted-foreground",
            pinAction ? "max-[360px]:grid max-[360px]:grid-cols-2 sm:gap-x-1" : "gap-x-1",
            !reader && "-mr-2 -mb-1.5 max-sm:gap-x-0",
          )}>
            {openAction}
            {pinAction}
            <Button
              size="sm"
              variant="ghost"
              className={cn("px-2", !reader && "max-sm:h-10")}
              id={note.openerId}
              onClick={() => note.edit(fav.note ?? "")}
            >
              {fav.note ? "Edit note" : "Add note"}
            </Button>
            <CopyButton value={quote} showLabel={reader} label="Copy text" idleText={pinAction ? "Copy" : "Copy text"}
              className={cn("h-9 px-2", pinAction && "gap-1", !reader && "w-9 max-sm:size-10")} />
            <Button
              size="sm"
              variant="ghost"
              className={cn("px-2 hover:text-destructive", !reader && "w-9 max-sm:size-10")}
              aria-label={reader ? "Delete" : "Remove"}
              data-remove-saved
              title={reader ? undefined : "Remove excerpt"}
              onClick={() => {
                remove.reset();
                setConfirming(true);
              }}
            >
              {reader ? "Delete" : <Trash2 aria-hidden="true" />}
            </Button>
          </div>
        </>
      )}
      {confirming && (
        <ConfirmDeleteDialog
          open
          onOpenChange={(open) => {
            if (!remove.isPending) setConfirming(open);
          }}
          title={reader ? "Delete this excerpt?" : "Remove this excerpt?"}
          description={
            <>
              This also removes the excerpt and its note from Favorites.
              {remove.isError && (
                <span role="alert" className="mt-2 block text-destructive">
                  Couldn’t remove this excerpt. Try again.
                </span>
              )}
            </>
          }
          confirmLabel={remove.isPending ? "Removing…" : reader ? "Delete excerpt" : "Remove excerpt"}
          pending={remove.isPending}
          onConfirm={() => remove.mutate()}
          returnFocus={() => beside.current}
        />
      )}
    </>
  );
}
