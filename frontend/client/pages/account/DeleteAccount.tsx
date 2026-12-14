import type { Dispatch, SetStateAction } from "react";
import type { NavigateFunction } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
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
    <Card className="border-destructive/40 p-6">
      <h2 className="text-xl font-semibold text-destructive">
        Delete account
      </h2>
      <p className="mt-1 text-sm prose-copy">
        This permanently deletes your account and revokes your API keys.
        Usage data is retained.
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
    </Card>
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
          <Button
            type="button"
            variant="destructive"
            disabled={deletePending || deleteConfirmText !== "Delete"}
            onClick={async () => {
              setDeletePending(true);
              try {
                await deleteAccount({ confirm: deleteConfirmText });
                toast({ title: "Account deleted" });
                setDeleteDialogOpen(false);
                logout();
                navigate("/");
              } catch (err) {
                toast({ title: "Delete failed", description: String(err) });
              } finally {
                setDeletePending(false);
              }
            }}
          >
            Delete account
          </Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
