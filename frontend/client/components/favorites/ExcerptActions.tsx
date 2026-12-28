import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState, type ReactNode } from "react";
import { ConfirmDeleteDialog } from "@/components/favorites/ConfirmDeleteDialog";
import { Button } from "@/components/ui/button";
import { CopyButton } from "@/components/ui/copy-button";
import { Textarea } from "@/components/ui/textarea";
import { useFavorites } from "@/contexts/FavoritesContext";
import { patchFavorite, type Favorite } from "@/lib/favorites-api";
import { keys } from "@/lib/query-keys";
import { cn } from "@/lib/utils";

export function ExcerptActions({ fav, userId, source, quote, reader = false, pinAction, onDeleted }: {
  fav: Favorite;
  userId: string;
  source: string;
  quote: string;
  reader?: boolean;
  pinAction?: ReactNode;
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

  return (
    <>
      {draft !== null ? (
        <form
          className="space-y-2"
          onSubmit={(event) => {
            event.preventDefault();
            change.mutate("save");
          }}
        >
          <Textarea
            autoFocus
            aria-label={`Note for ${source}`}
            value={draft}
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
              : "text-sm leading-relaxed whitespace-pre-wrap text-muted-foreground"}>
              <span className="sr-only">Note. </span>{fav.note}
            </p>
          )}
          <div className={cn(
            "-ml-2 flex flex-wrap items-center text-sm text-muted-foreground",
            pinAction ? "max-[360px]:grid max-[360px]:grid-cols-2 sm:gap-x-1" : "gap-x-1",
          )}>
            {pinAction}
            <Button
              size="sm"
              variant="ghost"
              className="px-2"
              onClick={() => {
                change.reset();
                setDraft(fav.note ?? "");
              }}
            >
              {fav.note ? "Edit note" : "Add note"}
            </Button>
            <CopyButton value={quote} showLabel label="Copy text" idleText={pinAction ? "Copy" : "Copy text"}
              className={cn("h-9 px-2", pinAction && "gap-1")} />
            <Button
              size="sm"
              variant="ghost"
              className="px-2 hover:text-destructive"
              onClick={() => {
                change.reset();
                setConfirming(true);
              }}
            >
              {reader ? "Delete" : "Remove"}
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
