import { useEffect, useMemo, useRef, useState } from "react";
import { Tag as TagIcon, Trash2 } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { useFavorites } from "@/contexts/FavoritesContext";
import { type FavoriteTag } from "@/lib/favorites-api";
import { CatalogStatus } from "./CatalogStatus";
import { DeleteTagDialog } from "./DeleteTagDialog";
import { useNewTagForm } from "./NewTagForm";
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
  const { tags, ensureTagsLoaded } = useFavorites();
  const [open, setOpen] = useState(false);
  const newTagForm = useNewTagForm({
    inputLabel: "New tag name",
    onCreated: (tag) => onTagChange(tag, true),
    onCreatingChange,
  });
  const [tagPendingDelete, setTagPendingDelete] = useState<FavoriteTag | null>(
    null,
  );
  const trigger = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    ensureTagsLoaded();
  }, [ensureTagsLoaded]);

  const selectedTags = useMemo(
    () => tags.filter((t) => selectedTagIds.includes(t.id)),
    [tags, selectedTagIds],
  );

  const label = triggerLabel ?? (selectedTags.length === 0 ? "Add tag" : "Edit tags");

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
          {newTagForm}
        </PopoverContent>
      </Popover>
      <DeleteTagDialog
        tag={tagPendingDelete}
        onClose={() => setTagPendingDelete(null)}
        // Deleting a tag already detaches it from every saved favorite.
        onDeleted={onTagDeleted}
        returnFocus={() => trigger.current}
      />
    </div>
  );
}
