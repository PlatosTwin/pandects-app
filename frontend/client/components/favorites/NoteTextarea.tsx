import { useId } from "react";
import { Textarea, type TextareaProps } from "@/components/ui/textarea";

type NoteTextareaProps = Omit<TextareaProps, "onKeyDown" | "aria-describedby" | "disabled" | "readOnly"> & {
  saving: boolean;
  onSave: () => void;
};

export function NoteTextarea({ onSave, saving, ...props }: NoteTextareaProps) {
  const hint = useId();
  return (
    <div className="grid gap-1.5">
      <Textarea
        {...props}
        readOnly={saving}
        aria-describedby={hint}
        onKeyDown={event => {
          if (event.key !== "Enter" || event.shiftKey) return;
          // Enter can confirm an IME candidate, including Safari's final keydown.
          if (event.nativeEvent.isComposing || event.keyCode === 229) return;
          event.preventDefault();
          if (!event.repeat && !saving) onSave();
        }}
      />
      <span id={hint} className="text-xs font-normal text-muted-foreground">
        Enter to save · Shift+Enter for a new line
      </span>
    </div>
  );
}
