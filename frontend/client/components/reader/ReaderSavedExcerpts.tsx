import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from "react";
import { createPortal } from "react-dom";
import { Link } from "react-router-dom";
import { ArrowRight, Bookmark, Pin, PinOff } from "lucide-react";
import { ExcerptActions } from "@/components/favorites/ExcerptActions";
import { contextString } from "@/components/favorites/helpers";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { useSavedExcerpts } from "@/hooks/use-saved-excerpts";
import { cn } from "@/lib/utils";
import { isExcerptLocation, regionNames, type ExcerptLocation } from "./excerpt-location";
import { source, useExcerptMarks, type SavedPassage } from "./use-excerpt-marks";
import type { ExcerptPins } from "./use-excerpt-pins";
import type { JumpOptions } from "./use-reader-jump";

interface Props {
  pins: ExcerptPins;
  userId: string;
  agreementUuid: string;
  requestedId?: string;
  contentRef: RefObject<HTMLElement | null>;
  onGoToSection: (uuid: string, options?: JumpOptions) => void;
  onGoToExcerpt: (location: ExcerptLocation, section: string | null, quote: string, options?: JumpOptions) => void;
  claimFocus: (event: Event) => boolean;
}

const panel = "max-h-[min(65dvh,32rem)] w-[min(24rem,calc(100vw-2rem))] overflow-y-auto overscroll-contain p-0 text-sm";

export function ReaderSavedExcerpts({ pins, userId, agreementUuid, requestedId, contentRef, onGoToSection, onGoToExcerpt, claimFocus }: Props) {
  const [open, setOpen] = useState<"all" | { id: string; single: boolean } | null>(null);
  const excerpts = useSavedExcerpts(userId, agreementUuid);
  const passages = useMemo(() => (excerpts.data ?? []).flatMap(favorite => {
    if (favorite.agreement_uuid !== agreementUuid) return [];
    const quote = contextString(favorite, "quote");
    const location = favorite.context?.location;
    const region = isExcerptLocation(location) ? regionNames[location.region] : null;
    return quote ? [{
      favorite, quote,
      section: contextString(favorite, "section_uuid"),
      title: contextString(favorite, "section_title") ?? region ?? "Agreement text",
    }] : [];
  }), [excerpts.data, agreementUuid]);

  const byId = useMemo(() => new Map(passages.map(p => [p.favorite.id, p])), [passages]);
  const openWord = useCallback((id: string) => setOpen({ id, single: true }), []);
  const [hovered, setHovered] = useState<string | null>(null);
  const [focused, setFocused] = useState<string | null>(null);
  const margin = useExcerptMarks(contentRef, passages, openWord, hovered ?? focused);
  const jump = useCallback((passage: SavedPassage, options?: JumpOptions) => {
    const location = contentRef.current && source(contentRef.current, passage);
    if (location) onGoToExcerpt(location, passage.section, passage.quote, options);
    else if (passage.section) onGoToSection(passage.section, options);
    setOpen(null);
  }, [contentRef, onGoToExcerpt, onGoToSection]);

  const visited = useRef<string | null>(null);
  useEffect(() => {
    if (!requestedId || requestedId === visited.current) return;
    const passage = byId.get(requestedId);
    if (!passage) return;
    const frame = requestAnimationFrame(() => {
      visited.current = requestedId;
      jump(passage, { focus: "idle" });
    });
    return () => cancelAnimationFrame(frame);
  }, [requestedId, byId, jump]);

  if (!passages.length && !excerpts.isError) return null;
  const cards = (items: SavedPassage[], view: "list" | "margin") => (
    <ul className="divide-y">
      {items.map(passage => {
        const { favorite, quote, title } = passage;
        const location = favorite.context?.location;
        const canPin = isExcerptLocation(location);
        const pinned = canPin && pins.find({ quote, location });
        const pinLabel = pinned ? "Unpin from top" : "Pin to top";
        return (
          <li key={favorite.id} className="space-y-2 px-4 py-3 wrap-anywhere">
            {view === "list" && (passage.section || canPin) ? (
              <button type="button" onClick={() => jump(passage)}
                className="group block w-full space-y-1.5 rounded-sm text-left focus-visible:ring-2 focus-visible:ring-ring">
                <span className="flex items-center justify-between gap-3 text-xs font-medium text-primary">
                  <span className="truncate">{title}</span>
                  <span className="inline-flex shrink-0 items-center gap-1 group-hover:underline">
                    Go to passage <ArrowRight className="size-3.5" aria-hidden="true" />
                  </span>
                </span>
                <span className="line-clamp-5 whitespace-pre-wrap leading-relaxed group-hover:text-primary">{quote}</span>
              </button>
            ) : (
              <>
                <p className="text-xs text-muted-foreground">
                  {view === "margin" ? title : "Exact location unavailable"}
                </p>
                <p className={cn("whitespace-pre-wrap leading-relaxed", view === "margin" && "line-clamp-5")}>
                  {quote}
                </p>
              </>
            )}
            <ExcerptActions reader fav={favorite} userId={userId} quote={quote} source={title}
              pinAction={canPin && (
                <Button size="sm" variant="ghost" className="gap-1 px-2" title={pinLabel} aria-label={pinLabel}
                  onClick={() => {
                    if (pinned) pins.unpin(pinned.id);
                    else pins.pin({ id: favorite.item_uuid, quote, location, sectionUuid: passage.section, sectionTitle: title });
                  }}>
                  {pinned ? <PinOff aria-hidden="true" /> : <Pin aria-hidden="true" />}
                  {pinned ? "Unpin" : "Pin"}
                </Button>
              )}
              onDeleted={() => {
                if (open !== "all" || passages.length === 1) setOpen(null);
              }} />
          </li>
        );
      })}
    </ul>
  );

  return (
    <>
      <Popover open={open === "all"} onOpenChange={next => setOpen(next ? "all" : null)}>
        <PopoverTrigger asChild>
          <Button variant="ghost" size="sm" className="h-10 shrink-0 gap-1 px-1.5 text-primary"
            aria-label={excerpts.isError ? "Couldn’t load saved excerpts" : `Saved excerpts (${passages.length})`}>
            <Bookmark className="fill-current" aria-hidden="true" />
            <span className="hidden lg:inline">Saved</span>
            <span className="tabular-nums">{excerpts.isError ? "!" : passages.length}</span>
          </Button>
        </PopoverTrigger>
        <PopoverContent align="end" collisionPadding={12} aria-label="Saved in this agreement" className={panel} onCloseAutoFocus={claimFocus}>
          <div className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-3">
            <h2 className="font-medium">Saved in this agreement</h2>
            <Link to="/account/excerpts" className="text-primary hover:underline">All excerpts</Link>
          </div>
          {excerpts.isError && <p role="alert" className="p-4">
            Couldn’t load excerpts. <button className="text-primary underline" onClick={() => void excerpts.refetch()}>Retry</button>
          </p>}
          {cards(passages, "list")}
        </PopoverContent>
      </Popover>
      {margin && createPortal(
        <div className="absolute top-0 right-full print:hidden" style={{ width: margin.width }}>
          {margin.lines.map(({ ids, top }) => {
            const group = ids.map(id => byId.get(id)).filter((p): p is SavedPassage => !!p);
            if (!group.length) return null;
            const active = open && open !== "all" && ids.includes(open.id) ? open : null;
            const label = group.length > 1 ? `View ${group.length} saved excerpts` : "View saved passage";
            return (
              <Popover key={ids[0]} open={!!active}
                onOpenChange={next => setOpen(next ? { id: ids[0], single: false } : null)}>
                <PopoverTrigger asChild>
                  <button type="button" style={{ top }} title={label} aria-label={label}
                    onMouseEnter={() => setHovered(ids[0])}
                    onMouseLeave={() => setHovered(null)}
                    onFocus={event => {
                      if (event.currentTarget.matches(":focus-visible")) setFocused(ids[0]);
                    }}
                    onBlur={() => setFocused(null)}
                    className="absolute flex h-[26px] w-full -translate-y-1/2 items-center justify-center rounded text-vermilion hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring">
                    <Bookmark className="size-4 fill-current" aria-hidden="true" />
                    {group.length > 1 && <span className="absolute text-[10px] font-semibold text-white">{group.length}</span>}
                  </button>
                </PopoverTrigger>
                <PopoverContent align="start" collisionPadding={12} aria-label="Saved passage" className={panel}>
                  {cards(active?.single ? group.filter(p => p.favorite.id === active.id) : group, "margin")}
                </PopoverContent>
              </Popover>
            );
          })}
        </div>,
        margin.host,
      )}
    </>
  );
}
