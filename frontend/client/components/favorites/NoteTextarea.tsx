import { useId } from "react";
import { Textarea, type TextareaProps } from "@/components/ui/textarea";
import { useMediaQuery } from "@/hooks/use-media-query";

type NoteTextareaProps = Omit<TextareaProps, "onKeyDown" | "aria-describedby" | "disabled" | "readOnly"> & {
  saving: boolean;
  onSave: () => void;
};

export function NoteTextarea({ onSave, saving, ...props }: NoteTextareaProps) {
  const hint = useId();
  // Most on-screen keyboards cannot type Shift+Enter, so there Return is a new
  // line and the button saves. A keyboard on a tablet saves with Cmd or Ctrl.
  const touch = useMediaQuery("(pointer: coarse)");
  return (
    <div className="grid gap-1.5">
      <Textarea
        {...props}
        readOnly={saving}
        aria-describedby={touch ? undefined : hint}
        onKeyDown={event => {
          if (event.key !== "Enter" || event.shiftKey) return;
          if (touch && !event.metaKey && !event.ctrlKey) return;
          // Enter can confirm an IME candidate, including Safari's final keydown.
          if (event.nativeEvent.isComposing || event.keyCode === 229) return;
          event.preventDefault();
          if (!event.repeat && !saving) onSave();
        }}
      />
      {touch ? null : (
        <span id={hint} className="text-xs font-normal text-muted-foreground">
          Enter to save · Shift+Enter for a new line
        </span>
      )}
    </div>
  );
}
