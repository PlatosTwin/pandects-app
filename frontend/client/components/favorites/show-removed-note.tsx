import { CopyButton } from "@/components/ui/copy-button";
import type { NoteDraftStore } from "@/contexts/FavoritesContext";
import { toast } from "@/hooks/use-toast";

const PREVIEW_LENGTH = 100;

/** The item is gone, so this message is the only place that still holds the note. */
export function showRemovedNote(store: NoteDraftStore, note: string) {
  const text = Array.from(note.trim());
  const { dismiss } = toast({
    title: "Couldn’t save your note",
    description: (
      <span className="wrap-anywhere">
        The item was removed from Favorites. Your note was:{" "}
        {text.slice(0, PREVIEW_LENGTH).join("")}{text.length > PREVIEW_LENGTH && "…"}
      </span>
    ),
    action: <CopyButton variant="outline" className="shrink-0" value={note} showLabel label="Copy note" idleText="Copy note" />,
    variant: "destructive",
    duration: Infinity,
  });
  const before = store.onEnd;
  store.onEnd = () => {
    before?.();
    dismiss();
  };
}
