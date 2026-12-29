import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Trash2 } from "lucide-react";
import { useState, type ReactNode } from "react";
import { ConfirmDeleteDialog } from "@/components/favorites/ConfirmDeleteDialog";
import { Button } from "@/components/ui/button";
import { CopyButton } from "@/components/ui/copy-button";
import { NoteTextarea } from "@/components/favorites/NoteTextarea";
import { useFavorites } from "@/contexts/FavoritesContext";
import { patchFavorite, type Favorite } from "@/lib/favorites-api";
import { keys } from "@/lib/query-keys";
import { cn } from "@/lib/utils";

export function ExcerptActions({ fav, userId, source, quote, reader = false, pinAction, openAction, onDeleted }: {
  fav: Favorite;
  userId: string;
  source: string;
  quote: string;
  reader?: boolean;
  pinAction?: ReactNode;
  openAction?: ReactNode;
  onDeleted?: () => void;
}) {
  const client = useQueryClient();
  const { deleteFavorite } = useFavorites();
  const [draft, setDraft] = useState<string | null>(null);
  const [confirming, setConfirming] = useState(false);
  const change = useMutation({
    gcTime: 0,
    mutationFn: async (action: "save" | "remove") => {
      if (action === "remove") {
        await deleteFavorite("excerpt", fav.item_uuid, fav.id);
        return null;
      }
      return (await patchFavorite(fav.id, { note: draft?.trim() || null })).favorite;
    },
    onSuccess: (updated) => {
      // Both the full Favorites list and this account's excerpts share this prefix.
      client.setQueriesData<Favorite[]>({ queryKey: keys.favorites.list(userId) }, (items) =>
        updated
          ? items?.map((item) => item.id === fav.id ? updated : item)
          : items?.filter((item) => item.id !== fav.id),
      );
      setDraft(null);
      setConfirming(false);
      if (!updated) onDeleted?.();
    },
  });

  const saveNote = () => {
    if (!change.isPending) change.mutate("save");
  };

  return (
    <>
      {draft !== null ? (
        <form
          className="space-y-2"
          onSubmit={(event) => {
            event.preventDefault();
            saveNote();
          }}
        >
          <NoteTextarea
            autoFocus
            aria-label={`Note for ${source}`}
            value={draft}
            onSave={saveNote}
            disabled={change.isPending}
            onChange={(event) => setDraft(event.target.value)}
          />
          {change.isError && (
            <p role="alert" className="text-sm text-destructive">Couldn’t save the note. Try again.</p>
          )}
          <div className="flex gap-2">
            <Button size="sm" disabled={change.isPending}>{change.isPending ? "Saving…" : "Save note"}</Button>
            <Button type="button" variant="ghost" size="sm" disabled={change.isPending} onClick={() => setDraft(null)}>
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
              onClick={() => {
                change.reset();
                setDraft(fav.note ?? "");
              }}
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
              title={reader ? undefined : "Remove excerpt"}
              onClick={() => {
                change.reset();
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
            if (!change.isPending) setConfirming(open);
          }}
          title={reader ? "Delete this excerpt?" : "Remove this excerpt?"}
          description={
            <>
              This also removes the excerpt and its note from Favorites.
              {change.isError && (
                <span role="alert" className="mt-2 block text-destructive">
                  Couldn’t remove this excerpt. Try again.
                </span>
              )}
            </>
          }
          confirmLabel={change.isPending ? "Removing…" : reader ? "Delete excerpt" : "Remove excerpt"}
          pending={change.isPending}
          onConfirm={() => change.mutate("remove")}
        />
      )}
    </>
  );
}
