import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { ChevronDown, Pencil, Trash2 } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { FocusableButton } from "@/components/ui/focusable-button";
import { Input } from "@/components/ui/input";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { ColorPicker } from "@/components/favorites/ColorPicker";
import { ConfirmDeleteDialog } from "@/components/favorites/ConfirmDeleteDialog";
import { TagPill } from "@/components/favorites/TagPill";
import { useFavorites } from "@/contexts/FavoritesContext";
import { CatalogStatus } from "./CatalogStatus";
import { refreshSavedIfGone } from "./refresh-saved";
import { restoreFocus } from "@/lib/restore-focus";
import { changedLabel, isNameSubmitKey, MAX_TAG_NAME_LENGTH } from "./helpers";
import { useToast } from "@/hooks/use-toast";
import { errorMessage } from "@/lib/api/client";
import { type FavoriteTag, type TagColor } from "@/lib/favorites-api";

export function TagsManager({
  onTagUpdated,
  onTagDeleted,
}: {
  onTagUpdated: (tag: FavoriteTag) => void;
  onTagDeleted: (tagId: string) => void;
}) {
  const { toast } = useToast();
  const client = useQueryClient();
  const { tags, tagCatalog, ensureTagsLoaded, updateTag, removeTag } = useFavorites();
  const [open, setOpen] = useState(false);
  const [editingTag, setEditingTag] = useState<FavoriteTag | null>(null);
  const [draftName, setDraftName] = useState("");
  const [draftColor, setDraftColor] = useState<TagColor>("blue");
  const [busyId, setBusyId] = useState<string | null>(null);
  const [tagPendingDelete, setTagPendingDelete] = useState<FavoriteTag | null>(
    null,
  );

  useEffect(() => {
    ensureTagsLoaded();
  }, [ensureTagsLoaded]);

  const trigger = useRef<HTMLButtonElement>(null);

  const beginEdit = (tag: FavoriteTag) => {
    setEditingTag(tag);
    setDraftName(tag.name);
    setDraftColor(tag.color);
  };

  const cancelEdit = () => {
    if (editingTag) restoreFocus(() => document.getElementById(`edit-${editingTag.id}`));
    setEditingTag(null);
    setDraftName("");
    setDraftColor("blue");
  };

  const handleSave = async () => {
    const name = draftName.trim();
    if (!name || !editingTag) return;
    const patch = changedLabel(editingTag, { name, color: draftColor });
    if (!Object.keys(patch).length) return cancelEdit();
    setBusyId(editingTag.id);
    try {
      const updated = await updateTag(editingTag.id, patch);
      onTagUpdated(updated);
      cancelEdit();
    } catch (error) {
      refreshSavedIfGone(client, error);
      toast({ title: "Couldn't update tag", description: errorMessage(error, "Please try again."), variant: "destructive" });
    } finally {
      setBusyId(null);
    }
  };

  const handleConfirmDelete = async () => {
    const tag = tagPendingDelete;
    if (!tag) return;
    setBusyId(tag.id);
    try {
      await removeTag(tag.id);
      onTagDeleted(tag.id);
      if (editingTag?.id === tag.id) cancelEdit();
      setTagPendingDelete(null);
    } catch (error) {
      refreshSavedIfGone(client, error);
      toast({ title: "Couldn't delete tag", description: errorMessage(error, "Please try again."), variant: "destructive" });
    } finally {
      setBusyId(null);
    }
  };

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <button
          ref={trigger}
          type="button"
          className="grid min-h-12 w-full grid-cols-[1fr_auto] items-center gap-2 px-3 py-2 text-left transition-colors hover:bg-muted/60 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring data-[state=open]:bg-muted"
          aria-label={open ? "Close tag manager" : "Open tag manager"}
        >
          <span className="flex items-center gap-1.5 text-sm font-medium text-foreground">
            Tags
            {(tags.length > 0 || tagCatalog.status === "success") && (
              <Badge variant="muted" className="px-1.5 text-xs tabular-nums">
                {tags.length}
              </Badge>
            )}
          </span>
          <span className="inline-flex h-7 items-center gap-1 rounded-md px-2 text-xs font-medium text-muted-foreground">
            <ChevronDown
              className={`h-3.5 w-3.5 transition-transform ${open ? "rotate-180" : ""}`}
              aria-hidden="true"
            />
            Manage
          </span>
        </button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        sideOffset={8}
        aria-label="Manage tags"
        className="max-h-[var(--radix-popover-content-available-height)] w-[min(calc(100vw-2rem),42rem)] overflow-y-auto p-0"
      >
        <div className="p-3">
          <CatalogStatus name="tags" empty="No tags yet." />
          {tags.length > 0 && (
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
              {tags.map((tag) => {
                const editing = editingTag?.id === tag.id;
                const busy = busyId === tag.id;
                return (
                  <div
                    key={tag.id}
                    className="rounded-md border bg-background p-2"
                  >
                    {editing ? (
                      <div className="space-y-2">
                        <Input
                          aria-label={`Tag name for ${tag.name}`}
                          value={draftName}
                          maxLength={MAX_TAG_NAME_LENGTH}
                          onChange={(e) => setDraftName(e.target.value)}
                          onKeyDown={(e) => {
                            if (isNameSubmitKey(e) && !busy) {
                              e.preventDefault();
                              void handleSave();
                            }
                          }}
                          className="h-11 text-sm sm:h-8"
                          autoFocus
                        />
                        <div className="flex flex-wrap gap-1.5">
                          <ColorPicker
                            value={draftColor}
                            onChange={setDraftColor}
                          />
                        </div>
                        <div className="flex justify-end gap-1">
                          <Button
                            type="button"
                            variant="ghost"
                            size="sm"
                            className="h-11 px-3 text-xs sm:h-7 sm:px-2"
                            onClick={cancelEdit}
                            disabled={busy}
                          >
                            Cancel
                          </Button>
                          <FocusableButton
                            type="button"
                            size="sm"
                            className="h-11 px-3 text-xs sm:h-7 sm:px-2"
                            onClick={() => void handleSave()}
                            inactive={busy || !draftName.trim()}
                          >
                            {busy ? "Saving..." : "Save"}
                          </FocusableButton>
                        </div>
                      </div>
                    ) : (
                      <div className="flex items-center justify-between gap-2">
                        <TagPill name={tag.name} color={tag.color} />
                        <div className="flex shrink-0 gap-1">
                          <Button
                            type="button"
                            variant="ghost"
                            size="icon"
                            className="h-11 w-11 sm:h-7 sm:w-7"
                            id={`edit-${tag.id}`}
                            aria-label={`Edit tag ${tag.name}`}
                            title={`Edit tag ${tag.name}`}
                            onClick={() => beginEdit(tag)}
                            disabled={busy}
                          >
                            <Pencil className="h-3.5 w-3.5" />
                          </Button>
                          <Button
                            type="button"
                            variant="ghost"
                            size="icon"
                            className="h-11 w-11 text-muted-foreground hover:text-destructive sm:h-7 sm:w-7"
                            aria-label={`Delete tag ${tag.name}`}
                            title={`Delete tag ${tag.name}`}
                            onClick={() => setTagPendingDelete(tag)}
                            disabled={busy}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </Button>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </PopoverContent>
      <ConfirmDeleteDialog
        open={tagPendingDelete !== null}
        onOpenChange={(nextOpen) => {
          if (!nextOpen && busyId === null) setTagPendingDelete(null);
        }}
        title="Delete tag?"
        description={
          tagPendingDelete
            ? `This permanently deletes "${tagPendingDelete.name}" and removes it from every favorite.`
            : ""
        }
        confirmLabel="Delete tag"
        pending={busyId !== null}
        onConfirm={() => void handleConfirmDelete()}
        returnFocus={() => trigger.current}
      />
    </Popover>
  );
}
