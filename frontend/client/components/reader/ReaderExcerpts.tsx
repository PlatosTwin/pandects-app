import { useId, useLayoutEffect, useRef, useState, type RefObject } from "react";
import { createPortal } from "react-dom";
import { useQueryClient } from "@tanstack/react-query";
import { Bookmark, Pin, PinOff, X } from "lucide-react";
import { useFavorites, type NoteDraft } from "@/contexts/FavoritesContext";
import { ExcerptActions } from "@/components/favorites/ExcerptActions";
import { useSavedExcerpts } from "@/hooks/use-saved-excerpts";
import { useToast } from "@/hooks/use-toast";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { UnsavedNote } from "@/components/favorites/NoteSaveError";
import { NoteTextarea } from "@/components/favorites/NoteTextarea";
import { refusalReason, updateNoteDraft } from "@/components/favorites/use-note-draft";
import { ApiError } from "@/lib/api/client";
import { listFavorites, MAX_EXCERPT_LENGTH, type Favorite } from "@/lib/favorites-api";
import { keys } from "@/lib/query-keys";
import { useExcerptSelection, type Passage } from "./use-excerpt-selection";
import { passageKey, sameExcerpt, type ExcerptDraft, type ExcerptPins } from "./use-excerpt-pins";
import { pointSelector, regionNames } from "./excerpt-location";
import { focusInText } from "./jump-focus";
import { sectionShortLabel, splitSearchHeading } from "@/lib/section-heading";

interface ReaderExcerptsProps {
  pins: ExcerptPins;
  userId: string;
  contentRef: RefObject<HTMLElement | null>;
  agreementUuid: string;
  target: string | null;
  acquirer: string | null;
  onGoToSection: (uuid: string) => void;
  onGoToExcerpt: (passage: Passage) => void;
  claimFocus: (event: Event) => boolean;
}

const savedLink = (
  <a href="/account/excerpts" target="_blank" rel="noopener noreferrer" className="underline">
    View saved excerpts<span className="sr-only"> (opens in a new tab)</span>
  </a>
);

// Source labels may be long in filings where a caption includes the first paragraph.
function excerptLabel(label: string | null) {
  return label && label.length > 1000 ? Array.from(label).slice(0, 1000).join("") : label;
}

/** Mounted only for signed-in readers and keyed by account and agreement. */
export function ReaderExcerpts({ pins, userId, contentRef, agreementUuid, target, acquirer, onGoToSection, onGoToExcerpt, claimFocus }: ReaderExcerptsProps) {
  const { upsertFavorite, noteDrafts } = useFavorites();
  const client = useQueryClient();
  const { toast } = useToast();
  const { selection, actionsRef, clearSelection } = useExcerptSelection(contentRef);
  const pinList = useRef<HTMLUListElement>(null);
  const firstPin = pins.items[0];
  useLayoutEffect(() => {
    if (pinList.current) pinList.current.scrollTop = 0;
  }, [firstPin]);
  const [draft, setDraft] = useState<ExcerptDraft | null>(null);
  /** Counts the openings of the dialog. */
  const [opening, setOpening] = useState(0);
  /** Where focus returns when the dialog closes: its button, or the passage. */
  const opener = useRef<{ button?: HTMLElement; passage: Passage } | null>(null);
  const returnFocus = (event: Event) => {
    if (claimFocus(event)) return;
    event.preventDefault();
    const { button, passage } = opener.current ?? {};
    const target = button?.isConnected
      ? button
      : passage && contentRef.current?.querySelector<HTMLElement>(pointSelector(passage.location.start));
    if (target) focusInText(target);
  };
  const excerpts = useSavedExcerpts(userId, agreementUuid);
  // When the first read fails, keep successful saves until the list recovers.
  const [confirmed, setConfirmed] = useState<Favorite[]>([]);
  if (excerpts.data && confirmed.length) setConfirmed([]);
  const saved = excerpts.data ?? confirmed;
  // A pin made before the first read has a local ID. Prefer the original
  // favorite when several notes already exist at the same passage.
  const savedFor = (passage: Passage & { id?: string }) => {
    const matches = (item: Favorite) =>
      item.agreement_uuid === agreementUuid && sameExcerpt(item.context, passage);
    const original = passage.id && saved.find(item => item.item_uuid === passage.id && matches(item));
    return original || saved.find(matches);
  };
  const savedDraft = draft && savedFor(draft);
  const noteId = useId();
  const [note, setNote] = useState("");
  /** The dialog opened with a note that was typed earlier. */
  const [returned, setReturned] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const tooLong = draft && draft.quote.length > MAX_EXCERPT_LENGTH && Array.from(draft.quote).length > MAX_EXCERPT_LENGTH;
  // A passage without a favorite has no favorite id to keep its note by.
  const draftKey = (passage: Passage) => JSON.stringify([userId, agreementUuid, passageKey(passage)]);
  const keptNote = (passage: Passage) => noteDrafts.items.get(draftKey(passage));
  /** An earlier save has failed or has no answer yet, so it can still arrive. */
  const unsettled = (passage: Passage) => (keptNote(passage)?.status ?? "editing") !== "editing";
  const draftFor = (passage: Passage): ExcerptDraft => pins.find(passage) ?? {
    ...passage,
    // A failed save can have arrived. The next one must not add a second excerpt.
    id: savedFor(passage)?.item_uuid ?? keptNote(passage)?.itemUuid ?? crypto.randomUUID(),
  };
  const keepNote = (passage: ExcerptDraft, text: string, status: NoteDraft["status"]) => {
    // A save without a known result keeps its id, also when it has no note.
    const kept: NoteDraft | undefined = text.trim() || status !== "editing" ? { text, editor: "", itemUuid: passage.id, base: null, sent: keptNote(passage)?.sent, status } : undefined;
    updateNoteDraft(noteDrafts, draftKey(passage), kept);
    return kept;
  };
  const cancel = () => {
    if (draft) keepNote(draft, "", unsettled(draft) ? "failed" : "editing");
    setDraft(null);
  };
  const openDraft = (passage: Passage, button?: HTMLElement) => {
    opener.current = { button, passage };
    clearSelection();
    setOpening(count => count + 1);
    setDraft(draftFor(passage));
    const text = keptNote(passage)?.text ?? "";
    setNote(text);
    setReturned(Boolean(text.trim()));
    setError("");
  };
  const pinSelection = () => {
    if (!selection) return;
    pins.pin(draftFor(selection));
    clearSelection();
  };
  const save = async () => {
    if (!draft || savedDraft || saving || tooLong || excerpts.isLoading) return;
    setSaving(true);
    setError("");
    const tried = unsettled(draft);
    const pending = keepNote(draft, note, "saving");
    const settle = (status: "failed" | "editing") => {
      // The person can have come back and typed more while this save ran.
      if (keptNote(draft) === pending) keepNote(draft, status === "failed" ? note : "", status);
    };
    const warnIfLeft = () => {
      if (document.getElementById(noteId) || noteDrafts.paused) return;
      toast({
        title: "Couldn’t save the excerpt",
        description: `Select the passage again to save it.${note.trim() ? " Your note is still there." : ""}`,
        variant: "destructive",
      });
    };
    const allExcerpts = keys.favorites.excerpts(userId);
    const queryKey = [...allExcerpts, agreementUuid];
    try {
      if (tried) {
        // That save can have arrived, and its note can have changed since.
        // Then the dialog shows the saved excerpt, with this note added for review.
        // Without that answer, do not save: it could replace a newer note.
        const rows = await listFavorites("excerpt", agreementUuid);
        const arrived = rows.find(item => item.item_uuid === draft.id);
        if (arrived) {
          await client.cancelQueries({ queryKey, exact: true });
          client.setQueryData(queryKey, rows);
          if (note.trim() && note.trim() !== arrived.note) warnIfLeft();
          return settle("failed");
        }
      }
      const kept = keptNote(draft);
      if (kept) kept.sent = note.trim() || null;
      const { created: _created, ...favorite } = await upsertFavorite({
        item_type: "excerpt",
        item_uuid: draft.id,
        note: note.trim() || null,
        context: {
          agreement_uuid: agreementUuid,
          section_uuid: draft.sectionUuid,
          section_title: excerptLabel(draft.sectionTitle),
          quote: draft.quote,
          location: draft.location,
          target: excerptLabel(target),
          acquirer: excerptLabel(acquirer),
        },
      });
      // The minimal save response omits the agreement UUID. A stale list
      // request must not replace the saved note or a subsequent edit.
      const row = { ...favorite, agreement_uuid: agreementUuid };
      await client.cancelQueries({ queryKey, exact: true });
      const updated = client.setQueryData<Favorite[]>(queryKey, items =>
        items && [row, ...items.filter(item => item.item_uuid !== row.item_uuid)],
      );
      if (!updated) {
        setConfirmed(items => [row, ...items]);
        void client.invalidateQueries({ queryKey, exact: true });
      }
      settle("editing");
      setDraft(null);
      toast({ title: "Excerpt saved", description: savedLink, className: "max-sm:fixed max-sm:inset-x-4 max-sm:bottom-4 max-sm:w-auto" });
    } catch (err) {
      settle("failed");
      warnIfLeft();
      const reason = refusalReason(err);
      setError(err instanceof ApiError && err.status === 401
        ? "Your session expired. Sign in again to save this excerpt."
        : reason
          ? `${reason} Your note is still here.`
          : "Could not save this excerpt. Your note is still here. Try again.");
    } finally {
      setSaving(false);
    }
  };
  return (
    <>
      {pins.items.length > 0 && (
        <div role="region" aria-label="Pinned excerpts" className="@container mx-auto min-w-0 w-full max-w-[720px] text-sm max-md:border-t md:pb-1.5">
          <ul ref={pinList} className="max-h-[30dvh] divide-y divide-border overflow-y-auto overscroll-contain">
            {pins.items.map(pin => {
              const isSaved = Boolean(savedFor(pin));
              const source = pin.sectionTitle?.trim() || regionNames[pin.location.region] || "Agreement text";
              const label = splitSearchHeading(source).number || sectionShortLabel(source);
              const description = `${pin.id}-source ${pin.id}`;
              return (
                <li key={pin.id} className="flex min-w-0 items-center">
                  <button
                    type="button"
                    aria-label="Jump to pinned excerpt"
                    aria-describedby={description}
                    title={source}
                    className="grid min-h-11 min-w-0 flex-1 reader-pin items-center rounded pr-2 text-left hover:bg-muted focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring md:min-h-9"
                    onClick={() => onGoToExcerpt(pin)}
                  >
                    <span id={`${pin.id}-source`} className="truncate pr-2 text-[13px] font-medium tabular-nums text-muted-foreground">{label}</span>
                    <span id={pin.id} className="truncate">{pin.quote}</span>
                  </button>
                  <Button
                    size="icon"
                    variant="ghost"
                    className="size-11 shrink-0 text-muted-foreground md:size-8"
                    aria-label={isSaved ? "View saved excerpt" : "Save pinned excerpt"}
                    title={isSaved ? "View saved excerpt" : "Save pinned excerpt"}
                    aria-describedby={description}
                    onClick={event => openDraft(pin, event.currentTarget)}
                  >
                    <Bookmark className={isSaved ? "fill-current text-primary" : undefined} aria-hidden="true" />
                  </Button>
                  <Button
                    size="icon"
                    variant="ghost"
                    className="size-11 shrink-0 text-muted-foreground md:size-8"
                    aria-label="Unpin excerpt"
                    aria-describedby={description}
                    onClick={() => pins.unpin(pin.id)}
                  >
                    <PinOff aria-hidden="true" />
                  </Button>
                </li>
              );
            })}
          </ul>
        </div>
      )}
      {selection && createPortal(
        <div
          ref={actionsRef}
          role="dialog"
          aria-label="Selected text"
          className="fixed z-50 flex w-60 max-w-[calc(100vw-1rem)] items-center justify-between gap-1 rounded-lg border border-border bg-popover p-1 text-popover-foreground shadow-overlay print:hidden"
          onBlur={event => {
            if (!event.currentTarget.contains(event.relatedTarget)) clearSelection();
          }}
          style={{
            top: selection.y,
            left: `clamp(min(50vw, 8rem), ${selection.x}px, max(50vw, 100vw - 8rem))`,
            translate: selection.above ? "-50% -100%" : "-50% 0",
          }}
        >
          <Button variant="ghost" size="sm" onMouseDown={event => event.preventDefault()} onClick={pinSelection}>
            <Pin aria-hidden="true" />Pin to top
          </Button>
          <Button variant="ghost" size="sm" onMouseDown={event => event.preventDefault()} onClick={() => openDraft(selection)}>
            <Bookmark aria-hidden="true" />Save
          </Button>
          <Button variant="ghost" size="icon" className="size-8" aria-label="Dismiss selection" onClick={clearSelection}>
            <X aria-hidden="true" />
          </Button>
        </div>,
        document.body,
      )}
      <Dialog open={draft !== null} onOpenChange={(open) => { if (!open && !saving) setDraft(null); }}>
        {/* A dialog that opens again while it closes would stay under the toast of its save, which then takes Escape. */}
        <DialogContent key={opening} onCloseAutoFocus={returnFocus} className="max-h-[85dvh] w-[min(32rem,calc(100%-2rem))] gap-4 overflow-y-auto rounded-lg p-5">
          <DialogHeader>
            <DialogTitle>{savedDraft ? "Saved excerpt" : "Save excerpt"}</DialogTitle>
            <DialogDescription className="wrap-anywhere">
              {[target, draft?.sectionTitle].filter(Boolean).join(" · ") || "Agreement text"}
            </DialogDescription>
          </DialogHeader>
          <blockquote className="max-h-[28dvh] overflow-y-auto whitespace-pre-wrap wrap-anywhere border-l-2 border-vermilion pl-3 text-sm leading-relaxed">
            {draft?.quote}
          </blockquote>
          {savedDraft && !excerpts.data ? (
            <>
              {savedDraft.note && <p className="whitespace-pre-wrap wrap-anywhere text-sm">{savedDraft.note}</p>}
              {excerpts.isError ? (
                <p role="alert" className="text-sm">
                  Couldn’t load saved excerpts.{" "}
                  <button type="button" className="underline" onClick={() => void excerpts.refetch()}>Retry</button>
                </p>
              ) : <p role="status" className="text-sm">Loading saved excerpts…</p>}
            </>
          ) : savedDraft && draft ? (
            <ExcerptActions reader fav={savedDraft} userId={userId} quote={draft.quote}
              pending={{
                note: note.trim() === savedDraft.note ? "" : note,
                sent: keptNote(draft)?.sent,
                onKept: () => updateNoteDraft(noteDrafts, draftKey(draft)),
              }}
              source={draft.sectionTitle ?? "Agreement text"} onDeleted={() => setDraft(null)} />
          ) : tooLong ? (
            <p role="alert" className="text-sm text-destructive">Select up to {MAX_EXCERPT_LENGTH.toLocaleString("en-US")} characters to save.</p>
          ) : (
            <div className="grid gap-1.5">
              <label htmlFor={noteId} className="text-sm font-medium">Note (optional)</label>
              {returned && <UnsavedNote />}
              <NoteTextarea
                id={noteId}
                value={note}
                onChange={event => {
                  setNote(event.target.value);
                  if (draft) keepNote(draft, event.target.value, unsettled(draft) ? "failed" : "editing");
                }}
                onSave={save}
                saving={saving}
              />
            </div>
          )}
          {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
          <div className="flex flex-wrap items-center justify-end gap-2">
            {draft?.sectionUuid && (
              <Button
                variant="link"
                size="sm"
                disabled={saving}
                className="mr-auto min-w-0 max-w-full px-0"
                onClick={() => {
                  if (!draft.sectionUuid) return;
                  onGoToSection(draft.sectionUuid);
                  setDraft(null);
                }}
              >
                <span className="truncate">Go to {sectionShortLabel(draft.sectionTitle)}</span>
              </Button>
            )}
            {savedDraft ? savedLink : (
              <>
                <Button variant="ghost" disabled={saving} onClick={cancel}>Cancel</Button>
                <Button disabled={saving || Boolean(tooLong) || excerpts.isLoading} onClick={() => void save()}>
                  {saving ? "Saving…" : excerpts.isLoading ? "Checking saved excerpts…" : "Save excerpt"}
                </Button>
              </>
            )}
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
