import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import { useFavorites } from "@/contexts/FavoritesContext";
import { useToast } from "@/hooks/use-toast";
import { errorMessage } from "@/lib/api/client";
import { type FavoriteTag } from "@/lib/favorites-api";
import { ConfirmDeleteDialog } from "./ConfirmDeleteDialog";
import { refreshSavedIfGone } from "./refresh-saved";

/** Asks before a tag is deleted, and deletes it. It is open while `tag` is set. */
export function DeleteTagDialog({
  tag,
  onClose,
  onDeleted,
  returnFocus,
}: {
  tag: FavoriteTag | null;
  onClose: () => void;
  onDeleted: (tagId: string) => void;
  returnFocus: () => HTMLElement | null;
}) {
  const { toast } = useToast();
  const client = useQueryClient();
  const { removeTag } = useFavorites();
  const [pending, setPending] = useState(false);

  const confirm = async () => {
    if (!tag) return;
    setPending(true);
    try {
      await removeTag(tag.id);
      onDeleted(tag.id);
      onClose();
    } catch (error) {
      refreshSavedIfGone(client, error);
      toast({
        title: "Couldn't delete tag",
        description: errorMessage(error, "Please try again."),
        variant: "destructive",
      });
    } finally {
      setPending(false);
    }
  };

  return (
    <ConfirmDeleteDialog
      open={tag !== null}
      onOpenChange={(nextOpen) => {
        if (!nextOpen && !pending) onClose();
      }}
      title="Delete tag?"
      description={tag ? `This permanently deletes "${tag.name}" and removes it from every favorite.` : ""}
      confirmLabel="Delete tag"
      pending={pending}
      onConfirm={() => void confirm()}
      returnFocus={returnFocus}
    />
  );
}
