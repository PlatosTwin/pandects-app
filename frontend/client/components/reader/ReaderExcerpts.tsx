import { useLayoutEffect, useRef, useState, type RefObject } from "react";
import { createPortal } from "react-dom";
import { useQueryClient } from "@tanstack/react-query";
import { Bookmark, Pin, PinOff, X } from "lucide-react";
import { useFavorites } from "@/contexts/FavoritesContext";
import { ExcerptActions } from "@/components/favorites/ExcerptActions";
import { useRemoveExcerpt, useSavedExcerpts } from "@/hooks/use-saved-excerpts";
import { toast } from "@/hooks/use-toast";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/textarea";
import { ApiError } from "@/lib/api/client";
import { MAX_EXCERPT_LENGTH, type Favorite } from "@/lib/favorites-api";
import { keys } from "@/lib/query-keys";
import { useExcerptSelection, type Passage } from "./use-excerpt-selection";
import { sameLocation, type ExcerptDraft, type ExcerptPins } from "./use-excerpt-pins";
import { sectionShortLabel } from "./section-text";

interface ReaderExcerptsProps {
  pins: ExcerptPins;
  userId: string;
  contentRef: RefObject<HTMLElement | null>;
  agreementUuid: string;
  target: string | null;
  acquirer: string | null;
  onGoToSection: (uuid: string) => void;
  onGoToExcerpt: (passage: Passage) => void;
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

function PinBookmark({ userId, pin, saved, onSave }: {
  userId: string;
  pin: ExcerptDraft;
  saved?: Favorite;
  onSave: (pin: ExcerptDraft) => void;
}) {
  const remove = useRemoveExcerpt(userId);
  const label = saved ? "Remove from Saved" : "Save pinned excerpt";
  return (
    <Button
      size="icon"
      variant="ghost"
      className="size-8 shrink-0"
      aria-label={label}
      title={saved?.note ? "Remove excerpt and note from Saved" : label}
      aria-describedby={pin.id}
      disabled={remove.isPending}
      aria-busy={remove.isPending}
      onClick={() => {
        if (!saved) return onSave(pin);
        remove.mutate(saved, {
          onError: () => toast({ title: "Couldn’t remove excerpt. Try again.", variant: "destructive" }),
        });
      }}
    >
      <Bookmark className={saved && !remove.isPending ? "fill-current text-primary" : undefined} aria-hidden="true" />
    </Button>
  );
}

/** Mounted only for signed-in readers and keyed by account and agreement. */
export function ReaderExcerpts({ pins, userId, contentRef, agreementUuid, target, acquirer, onGoToSection, onGoToExcerpt }: ReaderExcerptsProps) {
  const { upsertFavorite } = useFavorites();
  const client = useQueryClient();
  const { selection, actionsRef, clearSelection } = useExcerptSelection(contentRef);
  const pinList = useRef<HTMLUListElement>(null);
  const firstPin = pins.items[0];
  useLayoutEffect(() => {
    if (pinList.current) pinList.current.scrollTop = 0;
  }, [firstPin]);
  const [draft, setDraft] = useState<ExcerptDraft | null>(null);
  const { data: saved } = useSavedExcerpts(userId, agreementUuid);
  const savedDraft = draft && saved?.find(item => item.item_uuid === draft.id);
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const tooLong = draft && draft.quote.length > MAX_EXCERPT_LENGTH && Array.from(draft.quote).length > MAX_EXCERPT_LENGTH;
  const draftFor = (passage: Passage): ExcerptDraft => {
    const pinned = pins.find(passage.location);
    if (pinned) return pinned;
    const existing = saved?.find(item => item.agreement_uuid === agreementUuid &&
      item.context?.quote === passage.quote && sameLocation(item.context.location, passage.location));
    return { ...passage, id: existing?.item_uuid ?? crypto.randomUUID() };
  };
  const openDraft = (passage: Passage) => {
    clearSelection();
    setDraft(draftFor(passage));
    setNote("");
    setError("");
  };
  const pinSelection = () => {
    if (!selection) return;
    pins.pin(draftFor(selection));
    clearSelection();
  };
  const save = async () => {
    if (!draft || savedDraft || saving || tooLong) return;
    setSaving(true);
    setError("");
    try {
      await upsertFavorite({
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
      const queryKey = keys.favorites.excerpts(userId);
      await client.cancelQueries({ queryKey });
      void client.invalidateQueries({ queryKey });
      setDraft(null);
      toast({ title: "Excerpt saved", description: savedLink, className: "max-sm:fixed max-sm:inset-x-4 max-sm:bottom-4 max-sm:w-auto" });
    } catch (err) {
      setError(err instanceof ApiError && err.status === 401
        ? "Your session expired. Sign in again to save this excerpt."
        : "Could not save this excerpt. Your note is still here. Try again.");
    } finally {
      setSaving(false);
    }
  };
  return (
    <>
      {pins.items.length > 0 && (
        <div role="region" aria-label="Pinned excerpts" className="mb-2 rounded-md border border-border bg-card text-sm shadow-raised">
          <ul ref={pinList} className="max-h-[30dvh] divide-y divide-border overflow-y-auto overscroll-contain">
            {pins.items.map(pin => {
              const favorite = saved?.find(item => item.item_uuid === pin.id);
              return (
                <li key={pin.id} className="flex min-w-0 items-center gap-1 px-1 py-1 sm:gap-2 sm:px-2">
                  <Pin className="ml-1 size-4 shrink-0 text-vermilion" aria-hidden="true" />
                  <button
                    type="button"
                    aria-label="Jump to pinned excerpt"
                    aria-describedby={pin.id}
                    title="Jump to pinned excerpt"
                    className="min-w-0 flex-1 rounded px-1 text-left hover:bg-muted focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
                    onClick={() => onGoToExcerpt(pin)}
                  >
                    <span id={pin.id} className="line-clamp-2 wrap-anywhere leading-snug">{pin.quote}</span>
                  </button>
                  <PinBookmark userId={userId} pin={pin} saved={favorite} onSave={openDraft} />
                  <Button
                    size="icon"
                    variant="ghost"
                    className="size-8 shrink-0"
                    aria-label="Unpin excerpt"
                    aria-describedby={pin.id}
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
        <DialogContent className="max-h-[85dvh] w-[min(32rem,calc(100%-2rem))] gap-4 overflow-y-auto rounded-lg p-5">
          <DialogHeader>
            <DialogTitle>{savedDraft ? "Saved excerpt" : "Save excerpt"}</DialogTitle>
            <DialogDescription className="wrap-anywhere">
              {[target, draft?.sectionTitle].filter(Boolean).join(" · ") || "Agreement text"}
            </DialogDescription>
          </DialogHeader>
          <blockquote className="max-h-[28dvh] overflow-y-auto whitespace-pre-wrap wrap-anywhere border-l-2 border-vermilion pl-3 text-sm leading-relaxed">
            {draft?.quote}
          </blockquote>
          {savedDraft && draft ? (
            <ExcerptActions reader fav={savedDraft} userId={userId} quote={draft.quote}
              source={draft.sectionTitle ?? "Agreement text"} onDeleted={() => setDraft(null)} />
          ) : tooLong ? (
            <p role="alert" className="text-sm text-destructive">Select up to {MAX_EXCERPT_LENGTH.toLocaleString("en-US")} characters to save.</p>
          ) : (
            <label className="grid gap-1.5 text-sm font-medium">
              Note (optional)
              <Textarea value={note} onChange={event => setNote(event.target.value)} disabled={saving} className="font-normal" />
            </label>
          )}
          {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
          <div className="flex flex-wrap items-center justify-end gap-2">
            {draft?.sectionUuid && (
              <Button
                variant="link"
                size="sm"
                disabled={saving || Boolean(note.trim())}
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
            {savedDraft ? savedLink : <Button disabled={saving || Boolean(tooLong)} onClick={() => void save()}>
              {saving ? "Saving…" : "Save excerpt"}
            </Button>}
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
