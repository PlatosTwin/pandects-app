import { useEffect, useEffectEvent, useRef, type Dispatch, type SetStateAction } from "react";
import type { NavigateFunction } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { FocusableButton } from "@/components/ui/focusable-button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { toast } from "@/hooks/use-toast";
import { errorMessage } from "@/lib/api/client";
import { deleteAccount } from "@/lib/auth-api";

type DeleteAccountCardProps = {
  deletePending: boolean;
  setDeleteConfirmText: Dispatch<SetStateAction<string>>;
  setDeleteDialogOpen: Dispatch<SetStateAction<boolean>>;
};

export function DeleteAccountCard({
  deletePending,
  setDeleteConfirmText,
  setDeleteDialogOpen,
}: DeleteAccountCardProps) {
  return (
    <section className="border-t border-destructive/40 pt-6">
      <h2 className="text-xl font-semibold text-destructive">
        Delete account
      </h2>
      <p className="mt-1 text-sm prose-copy">
        Deleting your account ends your sessions and revokes your API keys and MCP access.
        Pandects keeps your saved items, projects, tags, and notes, and your usage, page-view,
        session, sign-in, and legal acceptance records, including IP addresses. It also keeps
        your sign-up source, API key and connected AI app records, and AI app feedback.
      </p>

      <div className="mt-4">
        <Button
          variant="destructive"
          onClick={() => {
            setDeleteConfirmText("");
            setDeleteDialogOpen(true);
          }}
          disabled={deletePending}
        >
          Delete account
        </Button>
      </div>
    </section>
  );
}

type DeleteAccountDialogProps = {
  deleteDialogOpen: boolean;
  setDeleteDialogOpen: Dispatch<SetStateAction<boolean>>;
  deleteConfirmText: string;
  setDeleteConfirmText: Dispatch<SetStateAction<string>>;
  deletePending: boolean;
  setDeletePending: Dispatch<SetStateAction<boolean>>;
  logout: () => void;
  navigate: NavigateFunction;
};

export function DeleteAccountDialog({
  deleteDialogOpen,
  setDeleteDialogOpen,
  deleteConfirmText,
  setDeleteConfirmText,
  deletePending,
  setDeletePending,
  logout,
  navigate,
}: DeleteAccountDialogProps) {
  const deleted = useRef(false);
  const endSession = useEffectEvent(() => {
    if (deleted.current) logout();
  });
  // A signed-out person cannot stay on this page: ProtectedRoute sends them to
  // the login page. So the session ends when the home page has replaced it.
  useEffect(() => () => endSession(), []);
  return (
    <AlertDialog open={deleteDialogOpen} onOpenChange={setDeleteDialogOpen}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Delete your account?</AlertDialogTitle>
          <AlertDialogDescription className="prose-copy">
            Type <span className="font-mono">Delete</span> to confirm. This
            cannot be undone.
          </AlertDialogDescription>
        </AlertDialogHeader>

        <div className="grid gap-2">
          <Label htmlFor="delete-confirm">Confirmation</Label>
          <Input
            id="delete-confirm"
            value={deleteConfirmText}
            onChange={(e) => setDeleteConfirmText(e.target.value)}
            placeholder="Type Delete"
            autoComplete="off"
          />
        </div>

        <AlertDialogFooter>
          <AlertDialogCancel disabled={deletePending}>Cancel</AlertDialogCancel>
          <FocusableButton
            type="button"
            variant="destructive"
            disabled={deleteConfirmText !== "Delete"}
            inactive={deletePending}
            onClick={async () => {
              setDeletePending(true);
              try {
                await deleteAccount({ confirm: deleteConfirmText });
                toast({ title: "Account deleted" });
                setDeleteDialogOpen(false);
                deleted.current = true;
                navigate("/");
              } catch (err) {
                toast({ title: "Delete failed", description: errorMessage(err, "Please try again.") });
              } finally {
                setDeletePending(false);
              }
            }}
          >
            Delete account
          </FocusableButton>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
