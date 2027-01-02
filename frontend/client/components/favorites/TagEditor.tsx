import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { Plus, Tag as TagIcon, Trash2 } from "lucide-react";

import { Button } from "@/components/ui/button";
import { FocusableButton } from "@/components/ui/focusable-button";
import { Input } from "@/components/ui/input";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { useToast } from "@/hooks/use-toast";
import { errorMessage } from "@/lib/api/client";
import { useFavorites } from "@/contexts/FavoritesContext";
import { type FavoriteTag, type TagColor } from "@/lib/favorites-api";
import { CatalogStatus } from "./CatalogStatus";
import { refreshSavedIfGone } from "./refresh-saved";
import { isNameSubmitKey, MAX_TAG_NAME_LENGTH } from "./helpers";
import { ColorPicker } from "./ColorPicker";
import { ConfirmDeleteDialog } from "./ConfirmDeleteDialog";
import { TagPill } from "./TagPill";

interface TagEditorProps {
  selectedTagIds: string[];
  onTagChange: (tag: FavoriteTag, selected: boolean) => void;
  onTagDeleted: (tagId: string) => void;
  onCreatingChange?: (creating: boolean) => void;
  showSelectedTags?: boolean;
  triggerLabel?: string;
  /** Tells assistive technology which row the button belongs to. */
  itemName?: string;
  helperText?: string;
}

export function TagEditor({
  selectedTagIds,
  onTagChange,
  onTagDeleted,
  onCreatingChange,
  showSelectedTags = true,
  triggerLabel,
  itemName,
  helperText = "Select a tag to attach it now.",
}: TagEditorProps) {
  const { toast } = useToast();
  const client = useQueryClient();
  const { tags, ensureTagsLoaded, createTag, removeTag } = useFavorites();
  const [open, setOpen] = useState(false);
  const [newName, setNewName] = useState("");
  const [newColor, setNewColor] = useState<TagColor>("blue");
  const [creating, setCreating] = useState(false);
  const [tagPendingDelete, setTagPendingDelete] = useState<FavoriteTag | null>(
    null,
  );
  const [deleting, setDeleting] = useState(false);
  const trigger = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    ensureTagsLoaded();
  }, [ensureTagsLoaded]);

  const selectedTags = useMemo(
    () => tags.filter((t) => selectedTagIds.includes(t.id)),
    [tags, selectedTagIds],
  );

  const label = triggerLabel ?? (selectedTags.length === 0 ? "Add tag" : "Edit tags");

  const handleCreate = async () => {
    const name = newName.trim();
    if (!name) return;
    setCreating(true);
    onCreatingChange?.(true);
    try {
      const tag = await createTag(name, newColor);
      onTagChange(tag, true);
      setNewName("");
    } catch (error) {
      toast({
        title: "Couldn't create tag",
        description: errorMessage(error, "Please try again."),
        variant: "destructive",
      });
    } finally {
      setCreating(false);
      onCreatingChange?.(false);
    }
  };

  const handleConfirmDeleteTag = async () => {
    const tag = tagPendingDelete;
    if (!tag) return;
    setDeleting(true);
    try {
      await removeTag(tag.id);
      // Deleting a tag already detaches it from every saved favorite.
      onTagDeleted(tag.id);
      setTagPendingDelete(null);
    } catch (error) {
      refreshSavedIfGone(client, error);
      toast({
        title: "Couldn't delete tag",
        description: errorMessage(error, "Please try again."),
        variant: "destructive",
      });
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {showSelectedTags
        ? selectedTags.map((t: FavoriteTag) => (
            <TagPill
              key={t.id}
              name={t.name}
              color={t.color}
              onRemove={() => onTagChange(t, false)}
            />
          ))
        : null}
      <Popover open={open} onOpenChange={setOpen}>
        <PopoverTrigger asChild>
          <Button
            ref={trigger}
            type="button"
            variant="outline"
            size="sm"
            className="h-11 gap-1 px-3 text-xs sm:h-6 sm:px-2"
            aria-label={itemName && `${label} for ${itemName}`}
          >
            <TagIcon className="h-3 w-3" aria-hidden="true" />
            {label}
          </Button>
        </PopoverTrigger>
        <PopoverContent
          aria-label="Edit tags"
          collisionPadding={8}
          className="max-h-[var(--radix-popover-content-available-height)] w-[min(18rem,calc(100vw-2rem))] space-y-2 overflow-y-auto overscroll-contain"
          onClick={(e) => e.stopPropagation()}
        >
          <CatalogStatus name="tags" empty="No tags yet." />
          {tags.length > 0 && (
            <div className="space-y-1">
              <div className="flex items-center justify-between gap-2">
                <div className="text-[11px] text-muted-foreground">
                  {helperText}
                </div>
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  className="h-11 px-3 text-xs sm:h-6 sm:px-2"
                  onClick={() => setOpen(false)}
                >
                  Done
                </Button>
              </div>
              <div className="max-h-36 space-y-1 overflow-y-auto pr-1">
                {tags.map((t) => (
                  <div
                    key={t.id}
                    className="grid grid-cols-[2.75rem_auto] items-center gap-1.5 sm:grid-cols-[1.5rem_auto]"
                  >
                    <button
                      type="button"
                      className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-md text-muted-foreground hover:bg-destructive/10 hover:text-destructive focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring sm:h-6 sm:w-6"
                      aria-label={`Delete tag ${t.name}`}
                      title={`Delete tag ${t.name}`}
                      onClick={() => setTagPendingDelete(t)}
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                    <TagPill
                      name={t.name}
                      color={t.color}
                      selected={selectedTagIds.includes(t.id)}
                      onClick={() => onTagChange(t, !selectedTagIds.includes(t.id))}
                      className="max-w-52 justify-self-start"
                    />
                  </div>
                ))}
              </div>
            </div>
          )}
          <div className="space-y-2 border-t pt-2">
            <div className="text-xs font-medium">New tag</div>
            <Input
              aria-label="New tag name"
              placeholder="Tag name"
              value={newName}
              maxLength={MAX_TAG_NAME_LENGTH}
              onChange={(e) => setNewName(e.target.value)}
              onKeyDown={(e) => {
                if (isNameSubmitKey(e)) {
                  e.preventDefault();
                  if (!creating) void handleCreate();
                }
              }}
              className="h-11 sm:h-8"
            />
            <div className="flex flex-wrap items-center gap-1.5">
              <ColorPicker
                value={newColor}
                onChange={setNewColor}
                buttonClassName="sm:h-5 sm:w-5"
              />
              <FocusableButton
                type="button"
                size="sm"
                className="ml-auto h-11 gap-1 px-3 text-xs sm:h-7 sm:px-2"
                onClick={() => void handleCreate()}
                inactive={creating || !newName.trim()}
              >
                <Plus className="h-3 w-3" />
                Create
              </FocusableButton>
            </div>
          </div>
        </PopoverContent>
      </Popover>
      <ConfirmDeleteDialog
        open={tagPendingDelete !== null}
        onOpenChange={(nextOpen) => {
          if (!nextOpen && !deleting) setTagPendingDelete(null);
        }}
        title="Delete tag?"
        description={
          tagPendingDelete
            ? `This permanently deletes "${tagPendingDelete.name}" and removes it from every favorite.`
            : ""
        }
        confirmLabel="Delete tag"
        pending={deleting}
        onConfirm={() => void handleConfirmDeleteTag()}
        returnFocus={() => trigger.current}
      />
    </div>
  );
}
