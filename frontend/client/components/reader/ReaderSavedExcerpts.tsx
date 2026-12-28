import { useEffect, useMemo, useState, type RefObject } from "react";
import { Bookmark } from "lucide-react";
import { contextString } from "@/components/favorites/helpers";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { useSavedExcerpts } from "@/hooks/use-saved-excerpts";
import { excerptRange, isExcerptLocation, legacyLocation, pointSelector, type ExcerptLocation } from "./excerpt-location";

interface Props {
  userId: string;
  agreementUuid: string;
  contentRef: RefObject<HTMLElement | null>;
  onGoToSection: (uuid: string) => void;
  onGoToExcerpt: (location: ExcerptLocation, section: string | null, quote: string) => void;
}

interface SavedPassage {
  id: string;
  quote: string;
  section: string | null;
  title: string | null;
  note: string | null;
  location: unknown;
}

function source(root: Element, passage: SavedPassage) {
  if (passage.location === undefined) return legacyLocation(root, passage.section, passage.quote);
  return isExcerptLocation(passage.location) ? passage.location : null;
}

const SAVED = "reader-saved";

export function ReaderSavedExcerpts({ userId, agreementUuid, contentRef, onGoToSection, onGoToExcerpt }: Props) {
  const [open, setOpen] = useState(false);
  const excerpts = useSavedExcerpts(userId, agreementUuid);
  const passages = useMemo(() => (excerpts.data ?? []).flatMap(fav => {
    if (fav.agreement_uuid !== agreementUuid) return [];
    const quote = contextString(fav, "quote");
    return quote ? [{
      id: fav.id, quote, note: fav.note,
      section: contextString(fav, "section_uuid"),
      title: contextString(fav, "section_title"),
      location: fav.context?.location,
    }] : [];
  }), [excerpts.data, agreementUuid]);

  useEffect(() => {
    const root = contentRef.current;
    if (!root || !passages.length || !CSS.highlights || typeof Highlight === "undefined") return;
    const mark = () => {
      const ranges: Range[] = [];
      for (const passage of passages) {
        const location = source(root, passage);
        if (!location) continue;
        const block = root.querySelector(pointSelector(location.start));
        const range = block && excerptRange(root, block, location, passage.quote);
        if (range) ranges.push(range);
      }
      if (ranges.length) CSS.highlights.set(SAVED, new Highlight(...ranges));
      else CSS.highlights.delete(SAVED);
    };
    mark();
    // Find, reading options and section expansion replace the original nodes.
    const observer = new MutationObserver(mark);
    observer.observe(root, { childList: true, subtree: true, characterData: true });
    return () => {
      observer.disconnect();
      CSS.highlights.delete(SAVED);
    };
  }, [contentRef, passages]);

  if (!passages.length && !excerpts.isError) return null;
  const jump = (passage: SavedPassage) => {
    const location = contentRef.current && source(contentRef.current, passage);
    if (location) onGoToExcerpt(location, passage.section, passage.quote);
    else if (passage.section) onGoToSection(passage.section);
    setOpen(false);
  };
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="ghost" size="sm" className="h-10 shrink-0 gap-1 px-1.5 text-primary"
          aria-label={excerpts.isError ? "Couldn’t load saved excerpts" : `Saved excerpts (${passages.length})`}>
          <Bookmark className="fill-current" aria-hidden="true" />
          <span className="hidden lg:inline">Saved</span>
          <span className="tabular-nums">{excerpts.isError ? "!" : passages.length}</span>
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" collisionPadding={12} aria-label="Saved in this agreement"
        className="max-h-[min(65dvh,32rem)] w-[min(24rem,calc(100vw-2rem))] overflow-y-auto overscroll-contain p-0 text-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-3">
          <h2 className="font-medium">Saved in this agreement</h2>
          <a href="/account/excerpts" className="text-primary hover:underline">All excerpts</a>
        </div>
        {excerpts.isError && <p role="alert" className="p-4">
          Couldn’t load excerpts. <button className="text-primary underline" onClick={() => void excerpts.refetch()}>Retry</button>
        </p>}
        <ul className="divide-y">
          {passages.map(passage => (
            <li key={passage.id}>
              <button type="button" disabled={!passage.section && !isExcerptLocation(passage.location)}
                onClick={() => jump(passage)}
                className="block w-full space-y-1 px-4 py-3 text-left wrap-anywhere enabled:hover:bg-muted focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring">
                {passage.title && <span className="block text-xs font-medium text-primary">{passage.title}</span>}
                <span className="block whitespace-pre-wrap leading-relaxed">{passage.quote}</span>
                {passage.note && <span className="block whitespace-pre-wrap border-l-2 border-vermilion pl-2 text-muted-foreground">{passage.note}</span>}
              </button>
            </li>
          ))}
        </ul>
      </PopoverContent>
    </Popover>
  );
}
