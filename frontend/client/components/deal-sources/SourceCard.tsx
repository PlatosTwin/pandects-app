import { useEffect, useRef, type PointerEventHandler, type RefObject } from "react";
import { ExternalLink } from "@/components/ui/external-link";
import { Popover, PopoverAnchor, PopoverContent } from "@/components/ui/popover";
import { publisher, type DealSource } from "@/lib/deal-sources";
import { formatDateValue } from "@/lib/format-utils";
import "./source-card.css";

interface SourceCardProps {
  label: string;
  sources: readonly DealSource[];
  anchor: RefObject<HTMLButtonElement | null>;
  /** Opened by a click, tap or key, so it takes focus and stays open. */
  pressed: boolean;
  onClose: () => void;
  onPointerDown: PointerEventHandler;
  onPointerEnter: PointerEventHandler;
  onPointerLeave: PointerEventHandler;
}

export default function SourceCard({ label, sources, anchor, pressed, onClose, ...hover }: SourceCardProps) {
  const card = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (pressed) card.current?.focus({ preventScroll: true });
  }, [pressed]);
  return (
    <Popover open onOpenChange={(open) => { if (!open) onClose(); }}>
      <PopoverAnchor virtualRef={anchor as RefObject<HTMLButtonElement>} />
      <PopoverContent
        ref={card}
        align="start"
        collisionPadding={12}
        className="source-card"
        aria-label={label + " sources"}
        // Inside a sheet, focus stays put unless it moves at this point.
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          if (pressed) card.current?.focus({ preventScroll: true });
        }}
        onCloseAutoFocus={(event) => event.preventDefault()}
        onEscapeKeyDown={() => {
          if (card.current?.contains(document.activeElement)) anchor.current?.focus();
        }}
        // Focus never entered a hover card, so focus moving elsewhere does not close it.
        onFocusOutside={(event) => {
          if (!pressed) event.preventDefault();
        }}
        // The value toggles the card itself.
        onInteractOutside={(event) => {
          if (anchor.current?.contains(event.target as Node)) event.preventDefault();
        }}
        {...hover}
      >
        <ul>
          {sources.map((source) => (
            <li key={source.url + source.quote}>
              {source.quote ? <blockquote cite={source.url}>{source.quote}</blockquote> : null}
              <p>
                {source.part ? <span>{source.part}</span> : null}
                <ExternalLink href={source.url}>{publisher(source.url)}</ExternalLink>
                {source.published_at ? <span>{formatDateValue(source.published_at)}</span> : null}
              </p>
            </li>
          ))}
        </ul>
      </PopoverContent>
    </Popover>
  );
}
