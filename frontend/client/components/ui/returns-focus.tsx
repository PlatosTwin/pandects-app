import { forwardRef, useState, type ComponentType, type RefAttributes } from "react";
import type { DialogContentProps } from "@radix-ui/react-dialog";
import { restoreFocus } from "@/lib/restore-focus";

/**
 * Radix returns focus only to a dialog's own trigger. A dialog that opens from
 * state or from the URL has none, and focus would drop to the document. This
 * remembers what had focus when the content mounted and returns to it on close.
 * A caller that prevents the default in `onCloseAutoFocus` places focus itself.
 * A caller that does not can call `restoreFocus` there, for when the opener is gone.
 */
export function returnsFocus(Content: ComponentType<DialogContentProps & RefAttributes<HTMLDivElement>>) {
  return forwardRef<HTMLDivElement, DialogContentProps>(
    function ReturnsFocus(props, ref) {
      // Read during the first render: an `autoFocus` field takes focus right after it.
      const [opener] = useState(() => document.activeElement);
      const onCloseAutoFocus = (event: Event) => {
        let placed = false;
        // Runs after Radix looked for a trigger, and before a fallback of the caller.
        restoreFocus(() => !placed && opener instanceof HTMLElement ? opener : null);
        props.onCloseAutoFocus?.(event);
        placed = event.defaultPrevented;
      };
      return <Content {...props} ref={ref} onCloseAutoFocus={onCloseAutoFocus} />;
    },
  );
}
