import { useState } from "react";
import { Plus } from "lucide-react";

import { FocusableButton } from "@/components/ui/focusable-button";
import { Input } from "@/components/ui/input";
import { useFavorites } from "@/contexts/FavoritesContext";
import { useToast } from "@/hooks/use-toast";
import { errorMessage } from "@/lib/api/client";
import { type FavoriteTag, type TagColor } from "@/lib/favorites-api";
import { ColorPicker } from "./ColorPicker";
import { isNameSubmitKey, MAX_TAG_NAME_LENGTH } from "./helpers";

/**
 * The form that creates a tag. A hook, so that the caller keeps the draft while
 * the popover that shows the form is closed.
 */
export function useNewTagForm({
  inputLabel,
  onCreated,
  onCreatingChange,
}: {
  inputLabel: string;
  onCreated: (tag: FavoriteTag) => void;
  onCreatingChange?: (creating: boolean) => void;
}) {
  const { toast } = useToast();
  const { createTag } = useFavorites();
  const [name, setName] = useState("");
  const [color, setColor] = useState<TagColor>("blue");
  const [creating, setCreating] = useState(false);

  const create = async () => {
    const trimmed = name.trim();
    if (!trimmed) return;
    setCreating(true);
    onCreatingChange?.(true);
    try {
      onCreated(await createTag(trimmed, color));
      setName("");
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

  return (
    <div className="space-y-2 border-t pt-2">
      <div className="text-xs font-medium">New tag</div>
      <Input
        aria-label={inputLabel}
        placeholder="Tag name"
        value={name}
        maxLength={MAX_TAG_NAME_LENGTH}
        onChange={(e) => setName(e.target.value)}
        onKeyDown={(e) => {
          if (isNameSubmitKey(e)) {
            e.preventDefault();
            if (!creating) void create();
          }
        }}
        className="h-11 sm:h-8"
      />
      <div className="flex flex-wrap items-center gap-1.5">
        <ColorPicker
          value={color}
          onChange={setColor}
          buttonClassName="sm:h-5 sm:w-5"
        />
        <FocusableButton
          type="button"
          size="sm"
          className="ml-auto h-11 gap-1 px-3 text-xs sm:h-7 sm:px-2"
          onClick={() => void create()}
          inactive={creating || !name.trim()}
        >
          <Plus className="h-3 w-3" />
          Create
        </FocusableButton>
      </div>
    </div>
  );
}
