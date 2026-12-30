import type { Dispatch, SetStateAction } from "react";
import { CopyButton } from "@/components/ui/copy-button";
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
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import type { ApiKeySummary } from "@/lib/auth-types";
import { restoreFocus } from "@/lib/restore-focus";
import { NEW_KEY_BUTTON_ID } from "./ApiKeysCard";

// The key list reloads after each change, so the button that opened the dialog can be gone.
const toNewKeyButton = () => restoreFocus(() => document.getElementById(NEW_KEY_BUTTON_ID));

type CreateApiKeyDialogProps = {
  createKeyDialogOpen: boolean;
  setCreateKeyDialogOpen: Dispatch<SetStateAction<boolean>>;
  newKeyName: string;
  setNewKeyName: Dispatch<SetStateAction<string>>;
  submitNewApiKey: () => Promise<void>;
  apiKeysPending: boolean;
};

export function CreateApiKeyDialog({
  createKeyDialogOpen,
  setCreateKeyDialogOpen,
  newKeyName,
  setNewKeyName,
  submitNewApiKey,
  apiKeysPending,
}: CreateApiKeyDialogProps) {
  return (
    <Dialog
      open={createKeyDialogOpen}
      onOpenChange={(open) => {
        setCreateKeyDialogOpen(open);
        if (!open) setNewKeyName("");
      }}
    >
      <DialogContent className="sm:max-w-md">
        <form
          className="grid gap-4"
          onSubmit={(e) => {
            e.preventDefault();
            void submitNewApiKey();
          }}
        >
          <DialogHeader>
            <DialogTitle>New API key</DialogTitle>
            <DialogDescription className="prose-copy">
              Add an optional name so you can tell keys apart in the list. You can leave it
              blank.
            </DialogDescription>
          </DialogHeader>
          <div className="grid gap-2">
            <Label htmlFor="api-key-new-dialog-name">Key name</Label>
            <Input
              id="api-key-new-dialog-name"
              value={newKeyName}
              maxLength={120}
              onChange={(e) => setNewKeyName(e.target.value)}
              placeholder="e.g. laptop, CI, research"
              autoComplete="off"
              autoFocus
              readOnly={apiKeysPending}
            />
          </div>
          <DialogFooter>
            <Button
              type="button"
              variant="outline"
              onClick={() => setCreateKeyDialogOpen(false)}
              disabled={apiKeysPending}
            >
              Cancel
            </Button>
            <FocusableButton type="submit" inactive={apiKeysPending}>
              {apiKeysPending ? "Creating…" : "Create key"}
            </FocusableButton>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

type RevealedApiKeyDialogProps = {
  revealedKey: string | null;
  setRevealedKey: Dispatch<SetStateAction<string | null>>;
};

export function RevealedApiKeyDialog({ revealedKey, setRevealedKey }: RevealedApiKeyDialogProps) {
  return (
    <AlertDialog
      open={!!revealedKey}
      onOpenChange={(open) => {
        if (!open) setRevealedKey(null);
      }}
    >
      <AlertDialogContent onCloseAutoFocus={toNewKeyButton}>
        <AlertDialogHeader>
          <AlertDialogTitle>Your new API key</AlertDialogTitle>
          <AlertDialogDescription className="prose-copy">
            Copy this now — you won’t be able to view it again.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <div className="flex items-start gap-2 rounded-md border bg-muted py-1 pl-3 pr-1 font-mono text-sm">
          <span className="min-w-0 flex-1 break-all py-1.5">{revealedKey}</span>
          <CopyButton
            value={revealedKey ?? ""}
            label="Copy API key"
            variant="outline"
            className="shrink-0 bg-background"
            disabled={!revealedKey}
          />
        </div>
        <AlertDialogFooter>
          <AlertDialogCancel>Close</AlertDialogCancel>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

type RevokeApiKeyDialogProps = {
  revokeDialogOpen: boolean;
  setRevokeDialogOpen: Dispatch<SetStateAction<boolean>>;
  revokeTargetKey: ApiKeySummary | null;
  setRevokeTargetKey: Dispatch<SetStateAction<ApiKeySummary | null>>;
  confirmRevokeKey: () => Promise<void>;
  apiKeysPending: boolean;
};

export function RevokeApiKeyDialog({
  revokeDialogOpen,
  setRevokeDialogOpen,
  revokeTargetKey,
  setRevokeTargetKey,
  confirmRevokeKey,
  apiKeysPending,
}: RevokeApiKeyDialogProps) {
  return (
    <AlertDialog
      open={revokeDialogOpen}
      onOpenChange={(open) => {
        setRevokeDialogOpen(open);
        if (!open) setRevokeTargetKey(null);
      }}
    >
      <AlertDialogContent onCloseAutoFocus={toNewKeyButton}>
        <AlertDialogHeader>
          <AlertDialogTitle>Revoke API key?</AlertDialogTitle>
          <AlertDialogDescription className="prose-copy">
            {revokeTargetKey ? (
              <>
                This will immediately disable{" "}
                <span className="font-medium">
                  {revokeTargetKey.name ?? `Key ${revokeTargetKey.prefix}`}
                </span>
                . This action cannot be undone.
              </>
            ) : (
              "This action cannot be undone."
            )}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel disabled={apiKeysPending}>Cancel</AlertDialogCancel>
          <FocusableButton
            type="button"
            variant="destructive"
            disabled={!revokeTargetKey}
            inactive={apiKeysPending}
            onClick={() => void confirmRevokeKey()}
          >
            Revoke key
          </FocusableButton>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

type PermanentDeleteApiKeyDialogProps = {
  permanentDeleteDialogOpen: boolean;
  setPermanentDeleteDialogOpen: Dispatch<SetStateAction<boolean>>;
  permanentDeleteTargetKey: ApiKeySummary | null;
  setPermanentDeleteTargetKey: Dispatch<SetStateAction<ApiKeySummary | null>>;
  confirmPermanentDeleteKey: () => Promise<void>;
  apiKeysPending: boolean;
};

export function PermanentDeleteApiKeyDialog({
  permanentDeleteDialogOpen,
  setPermanentDeleteDialogOpen,
  permanentDeleteTargetKey,
  setPermanentDeleteTargetKey,
  confirmPermanentDeleteKey,
  apiKeysPending,
}: PermanentDeleteApiKeyDialogProps) {
  return (
    <AlertDialog
      open={permanentDeleteDialogOpen}
      onOpenChange={(open) => {
        setPermanentDeleteDialogOpen(open);
        if (!open) setPermanentDeleteTargetKey(null);
      }}
    >
      <AlertDialogContent onCloseAutoFocus={toNewKeyButton}>
        <AlertDialogHeader>
          <AlertDialogTitle>Delete API key permanently?</AlertDialogTitle>
          <AlertDialogDescription className="prose-copy">
            {permanentDeleteTargetKey ? (
              <>
                <span className="font-medium text-foreground">
                  {permanentDeleteTargetKey.name ?? `Key ${permanentDeleteTargetKey.prefix}`}
                </span>{" "}
                will be removed from your account. Any API requests using this key will fail.
                Past usage stays in your account totals, but this key will no longer appear in
                the key list or per-key usage filter. This cannot be undone.
              </>
            ) : (
              "This cannot be undone."
            )}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel disabled={apiKeysPending}>Cancel</AlertDialogCancel>
          <FocusableButton
            type="button"
            variant="destructive"
            disabled={!permanentDeleteTargetKey}
            inactive={apiKeysPending}
            onClick={() => void confirmPermanentDeleteKey()}
          >
            Delete key
          </FocusableButton>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
