import { useRef, useState, type RefObject } from "react";
import { createPortal } from "react-dom";
import { useQueryClient } from "@tanstack/react-query";
import { Bookmark, Pin, PinOff, X } from "lucide-react";
import { useFavorites } from "@/contexts/FavoritesContext";
import { useToast } from "@/hooks/use-toast";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/textarea";
import { ApiError } from "@/lib/api/client";
import { MAX_EXCERPT_LENGTH } from "@/lib/favorites-api";
import { keys } from "@/lib/query-keys";
import { useExcerptSelection, type Passage } from "./use-excerpt-selection";
import { sectionShortLabel } from "./section-text";

interface ReaderExcerptsProps {
  userId: string;
  contentRef: RefObject<HTMLElement | null>;
  agreementUuid: string;
  target: string | null;
  acquirer: string | null;
  onGoToSection: (uuid: string) => void;
  onGoToExcerpt: (passage: Passage) => void;
}

interface Draft extends Passage {
  id: string;
  saved?: boolean;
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
export function ReaderExcerpts({ userId, contentRef, agreementUuid, target, acquirer, onGoToSection, onGoToExcerpt }: ReaderExcerptsProps) {
  const { upsertFavorite } = useFavorites();
  const client = useQueryClient();
  const { toast } = useToast();
  const { selection, actionsRef, clearSelection } = useExcerptSelection(contentRef);
  const [pins, setPins] = useState<Draft[]>([]);
  const pinList = useRef<HTMLUListElement>(null);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const tooLong = draft && draft.quote.length > MAX_EXCERPT_LENGTH && Array.from(draft.quote).length > MAX_EXCERPT_LENGTH;
  const findPin = (passage: Passage) => pins.find(p =>
    p.quote === passage.quote &&
    p.location.start.kind === passage.location.start.kind &&
    p.location.start.key === passage.location.start.key &&
    p.location.start.offset === passage.location.start.offset,
  );
  const openDraft = (passage: Passage) => {
    clearSelection();
    setDraft(findPin(passage) ?? { ...passage, id: crypto.randomUUID() });
    setNote("");
    setError("");
  };
  const pinSelection = () => {
    if (!selection) return;
    const pin = findPin(selection) ?? { ...selection, id: crypto.randomUUID() };
    setPins([pin, ...pins.filter(p => p.id !== pin.id)]);
    if (pinList.current) pinList.current.scrollTop = 0;
    clearSelection();
  };
  const save = async () => {
    if (!draft || draft.saved || saving || tooLong) return;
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
      setPins(current => current.map(p => p.id === draft.id ? { ...p, saved: true } : p));
      setDraft(null);
      toast({ title: "Excerpt saved", description: savedLink });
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
      {pins.length > 0 && (
        <div role="region" aria-label="Pinned excerpts" className="mb-2 rounded-md border border-border bg-card text-sm shadow-raised">
          <ul ref={pinList} className="max-h-[30dvh] divide-y divide-border overflow-y-auto overscroll-contain">
            {pins.map(pin => (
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
                <Button
                  size="icon"
                  variant="ghost"
                  className="size-8 shrink-0"
                  aria-label={pin.saved ? "View saved excerpt" : "Save pinned excerpt"}
                  title={pin.saved ? "View saved excerpt" : "Save pinned excerpt"}
                  aria-describedby={pin.id}
                  onClick={() => openDraft(pin)}
                >
                  <Bookmark className={pin.saved ? "fill-current text-primary" : undefined} aria-hidden="true" />
                </Button>
                <Button
                  size="icon"
                  variant="ghost"
                  className="size-8 shrink-0"
                  aria-label="Unpin excerpt"
                  aria-describedby={pin.id}
                  onClick={() => setPins(current => current.filter(p => p.id !== pin.id))}
                >
                  <PinOff aria-hidden="true" />
                </Button>
              </li>
            ))}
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
            <DialogTitle>{draft?.saved ? "Saved excerpt" : "Save excerpt"}</DialogTitle>
            <DialogDescription className="wrap-anywhere">
              {[target, draft?.sectionTitle].filter(Boolean).join(" · ") || "Agreement text"}
            </DialogDescription>
          </DialogHeader>
          <blockquote className="max-h-[28dvh] overflow-y-auto whitespace-pre-wrap wrap-anywhere border-l-2 border-vermilion pl-3 text-sm leading-relaxed">
            {draft?.quote}
          </blockquote>
          {draft?.saved ? null : tooLong ? (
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
            {draft?.saved ? savedLink : <Button disabled={saving || Boolean(tooLong)} onClick={() => void save()}>
              {saving ? "Saving…" : "Save excerpt"}
            </Button>}
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
