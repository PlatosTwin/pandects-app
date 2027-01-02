import { forwardRef } from "react";

import { Button, type ButtonProps } from "@/components/ui/button";
import { cn } from "@/lib/utils";

/**
 * A button that starts a save. A browser takes focus away from a button that
 * becomes `disabled`, which strands keyboard and screen reader users. While
 * `inactive`, this one keeps focus, looks disabled and ignores presses.
 */
export const FocusableButton = forwardRef<HTMLButtonElement, ButtonProps & { inactive: boolean }>(
  function FocusableButton({ inactive, className, onClick, ...props }, ref) {
    return (
      <Button
        ref={ref}
        aria-disabled={inactive || undefined}
        className={cn("aria-disabled:pointer-events-none aria-disabled:opacity-50", className)}
        onClick={(event) => {
          // Also stops a submit button from sending its form.
          if (inactive) event.preventDefault();
          else onClick?.(event);
        }}
        {...props}
      />
    );
  },
);
