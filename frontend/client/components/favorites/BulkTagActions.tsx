import { useEffect, useState } from "react";
import { Tag as TagIcon } from "lucide-react";

import { Button } from "@/components/ui/button";
import { FocusableButton } from "@/components/ui/focusable-button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { TagPill } from "@/components/favorites/TagPill";
import { useFavorites } from "@/contexts/FavoritesContext";
import { CatalogStatus } from "./CatalogStatus";
import { useNewTagForm } from "./NewTagForm";

export function BulkTagActions({
  disabled,
  onSubmit,
}: {
  disabled: boolean;
  onSubmit: (tagIds: string[], action: "add" | "remove") => Promise<void>;
}) {
  const { tags, ensureTagsLoaded } = useFavorites();
  const [open, setOpen] = useState(false);
  const [chosenTagIds, setSelectedTagIds] = useState<string[]>([]);
  // Another device can remove a chosen tag.
  const selectedTagIds = chosenTagIds.filter((id) => tags.some((tag) => tag.id === id));
  const [busy, setBusy] = useState(false);
  const newTagForm = useNewTagForm({
    inputLabel: "New bulk tag name",
    onCreated: (tag) => setSelectedTagIds((prev) => prev.includes(tag.id) ? prev : [...prev, tag.id]),
  });

  useEffect(() => {
    ensureTagsLoaded();
  }, [ensureTagsLoaded]);

  const toggleTag = (tagId: string) => {
    setSelectedTagIds((prev) =>
      prev.includes(tagId)
        ? prev.filter((id) => id !== tagId)
        : [...prev, tagId],
    );
  };

  const handleSubmit = async (action: "add" | "remove") => {
    if (selectedTagIds.length === 0) return;
    setBusy(true);
    try {
      await onSubmit(selectedTagIds, action);
      setSelectedTagIds([]);
      setOpen(false);
    } catch {
      // The caller owns the user-facing error toast.
    } finally {
      setBusy(false);
    }
  };

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="h-11 gap-1.5 sm:h-8"
          disabled={disabled}
        >
          <TagIcon className="h-3.5 w-3.5" aria-hidden="true" />
          Apply/remove tags
        </Button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        sideOffset={8}
        aria-label="Edit tags for selected favorites"
        collisionPadding={8}
        className="max-h-[var(--radix-popover-content-available-height)] w-[min(20rem,calc(100vw-2rem))] space-y-3 overflow-y-auto overscroll-contain"
      >
        <div className="space-y-2">
          <div className="text-xs font-medium text-muted-foreground">
            Bulk tags
          </div>
          <CatalogStatus name="tags" empty="No tags yet." />
          {tags.length > 0 && (
            <div className="max-h-40 space-y-1 overflow-y-auto pr-1">
              {tags.map((tag) => (
                <TagPill
                  key={tag.id}
                  name={tag.name}
                  color={tag.color}
                  selected={selectedTagIds.includes(tag.id)}
                  onClick={() => toggleTag(tag.id)}
                  className="max-w-full"
                />
              ))}
            </div>
          )}
        </div>

        {newTagForm}

        <div className="flex justify-end gap-2 border-t pt-2">
          <FocusableButton
            type="button"
            variant="outline"
            size="sm"
            className="h-11 sm:h-8"
            inactive={busy || selectedTagIds.length === 0}
            onClick={() => void handleSubmit("remove")}
          >
            Remove
          </FocusableButton>
          <FocusableButton
            type="button"
            size="sm"
            className="h-11 sm:h-8"
            inactive={busy || selectedTagIds.length === 0}
            onClick={() => void handleSubmit("add")}
          >
            Apply
          </FocusableButton>
        </div>
      </PopoverContent>
    </Popover>
  );
}
