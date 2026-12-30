import type { ReactNode } from "react";

import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { restoreFocus } from "@/components/favorites/helpers";
import { FocusableButton } from "@/components/ui/focusable-button";

/**
 * Destructive-action confirmation used in place of window.confirm. Radix
 * AlertDialog provides the focus trap, Escape-to-cancel, and initial focus.
 */
export function ConfirmDeleteDialog({
  open,
  onOpenChange,
  title,
  description,
  confirmLabel,
  onConfirm,
  returnFocus,
  pending = false,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  description: ReactNode;
  confirmLabel: string;
  onConfirm: () => void;
  /** Gets focus when the control that opened the dialog was deleted too. */
  returnFocus?: () => HTMLElement | null;
  pending?: boolean;
}) {
  return (
    <AlertDialog open={open} onOpenChange={onOpenChange}>
      <AlertDialogContent onCloseAutoFocus={() => { if (returnFocus) restoreFocus(returnFocus); }}>
        <AlertDialogHeader>
          <AlertDialogTitle>{title}</AlertDialogTitle>
          <AlertDialogDescription>{description}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel disabled={pending}>Cancel</AlertDialogCancel>
          <FocusableButton
            type="button"
            variant="destructive"
            inactive={pending}
            onClick={onConfirm}
          >
            {confirmLabel}
          </FocusableButton>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

export function ConfirmFavoriteRemoval({
  excerpt = false,
  ...actions
}: {
  excerpt?: boolean;
  onOpenChange: (open: boolean) => void;
  pending: boolean;
  onConfirm: () => void;
  returnFocus?: () => HTMLElement | null;
}) {
  return (
    <ConfirmDeleteDialog
      open
      title={excerpt ? "Remove this excerpt?" : "Remove this favorite?"}
      description={excerpt
        ? "This also removes the passage and its note from Saved excerpts."
        : "This removes the favorite from all projects and deletes its note and tag assignments."}
      confirmLabel={excerpt ? "Remove excerpt" : "Remove from favorites"}
      {...actions}
    />
  );
}
