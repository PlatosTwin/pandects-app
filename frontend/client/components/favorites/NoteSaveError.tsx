import type { NoteDraft } from "@/contexts/FavoritesContext";

/** Shown with a note that an earlier editor left unsaved. */
export function UnsavedNote() {
  return (
    <p role="status" className="text-xs text-muted-foreground">
      This note has unsaved changes. Save will apply them to Favorites.
    </p>
  );
}

/** Why a note is not saved. Renders nothing while there is no problem. */
export function NoteSaveError({ draft }: { draft: NoteDraft }) {
  if (draft.status === "conflict") {
    return (
      <div role="alert" className="space-y-1.5 text-sm">
        <p className="text-destructive">This note changed somewhere else. Your text is not saved.</p>
        {draft.base ? (
          <>
            <p>The saved note is now:</p>
            <p className="border-l-2 border-border pl-2.5 whitespace-pre-wrap wrap-anywhere text-muted-foreground">
              {draft.base}
            </p>
          </>
        ) : <p>The saved note is now empty.</p>}
        <p>Save replaces it with your text. Cancel keeps it.</p>
      </div>
    );
  }
  if (draft.status === "removed") {
    return (
      <p role="alert" className="text-sm text-destructive">
        This item was removed from Favorites, so the note can’t be saved. Copy your text to keep it.
      </p>
    );
  }
  if (draft.status !== "failed") return null;
  return <p role="alert" className="text-sm text-destructive">Couldn’t save the note. {draft.message ?? "Try again."}</p>;
}
