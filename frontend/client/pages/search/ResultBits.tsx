import { useEffect, useRef, useState, type ReactNode } from "react";
import { BadgeCheck, ChevronDown } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import { EntityName, hasEntityLink } from "@/components/entity/EntityName";
import { useEntityNames } from "@/hooks/use-entities";
import { sourceMatches } from "@/lib/normalized-matches";
import type { SavedSpan } from "./saved-passages";
import { Highlight } from "./Highlight";

/** "Target ← Acquirer", with the party role spelled out for screen readers. */
export function Parties({
  target,
  acquirer,
  agreement,
}: {
  target?: string | null;
  acquirer?: string | null;
  agreement?: string;
}) {
  const t = target?.trim() || "Unknown target";
  const a = acquirer?.trim() || "Unknown acquirer";
  const { data: names } = useEntityNames();
  // A native title would sit on top of a name's own tooltip.
  const linked = hasEntityLink(names, "company", t, agreement) || hasEntityLink(names, "company", a, agreement);
  return (
    <span className="min-w-0 max-w-full wrap-anywhere" title={linked ? undefined : `${t}, Acquirer: ${a}`}>
      <span className="font-medium text-foreground">
        <EntityName kind="company" name={t} agreement={agreement} />
      </span>
      <span aria-hidden="true"> ←</span>
      <span className="sr-only">, Acquirer:</span>{" "}
      <span>
        <EntityName kind="company" name={a} agreement={agreement} />
      </span>
    </span>
  );
}

/**
 * Joins meta-line items with a middle dot, skipping empty ones. The dot
 * trails the item before it, so a wrapped line never starts with a dot.
 */
export function MetaLine({ items }: { items: ReactNode[] }) {
  const present = items.filter((item) => item !== null && item !== undefined && item !== false && item !== "");
  return (
    <>
      {present.map((item, index) => (
        <span key={index} className="inline-flex min-w-0 max-w-full items-center gap-1.5">
          {item}
          {index < present.length - 1 ? (
            <span aria-hidden="true" className="shrink-0 text-muted-foreground/60">
              ·
            </span>
          ) : null}
        </span>
      ))}
    </>
  );
}

export function VerifiedBadge() {
  return (
    <Badge variant="success" className="gap-1" title="This agreement has been verified by hand.">
      <BadgeCheck className="h-3 w-3" aria-hidden="true" />
      Verified
    </Badge>
  );
}

/** Keep a little context before the first hit without cutting through a word. */
export function previewStart(text: string, pattern: RegExp | null | undefined, lead = 72): number {
  if (!pattern) return 0;
  const index = sourceMatches(text, pattern).next().value?.index ?? -1;
  if (index <= lead) return 0;
  const start = index - lead;
  const prefix = text.slice(start, index);
  const paragraph = prefix.lastIndexOf("\n");
  if (paragraph >= 0) return start + paragraph + 1;
  const sentence = prefix.search(/[.;:]\s+[^.;:]*$/);
  if (sentence >= 0) return start + sentence + 1;
  const space = prefix.search(/\s/);
  return space < 0 ? index : start + space + 1;
}

/**
 * Plain text clamped to `lines`, with a "Show full …" toggle when it
 * overflows. No inner scroll box, so the page wheel never gets trapped.
 */
export function ClampedText({
  text,
  pattern,
  saved,
  expansionKey,
  initialExpanded,
  lines = 6,
  moreLabel = "Show full section",
  className,
}: {
  text: string;
  pattern?: RegExp | null;
  saved?: readonly SavedSpan[];
  expansionKey?: string;
  initialExpanded?: boolean;
  lines?: 3 | 4 | 6;
  moreLabel?: string;
  className?: string;
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const [expanded, setExpanded] = useState(initialExpanded ?? false);
  const [overflowing, setOverflowing] = useState(false);

  useEffect(() => {
    const node = ref.current;
    if (!node || typeof ResizeObserver === "undefined" || expanded) return;
    const hit = node.querySelector("mark");
    const observer = new ResizeObserver(() => {
      if (hit) {
        // Keep the ellipsis off the last word, even in compact mode or at high zoom.
        const bottom = hit.getBoundingClientRect().bottom - node.getBoundingClientRect().top;
        const lineHeight = parseFloat(getComputedStyle(node).lineHeight);
        const throughHit = Math.ceil(bottom / lineHeight) + 1;
        node.style.webkitLineClamp = String(Math.max(lines, throughHit));
      }
      setOverflowing(node.scrollHeight > node.clientHeight + 1);
    });
    observer.observe(node);
    return () => {
      observer.disconnect();
      node.style.webkitLineClamp = "";
    };
  }, [text, pattern, lines, expanded, saved]);

  const clampClass = lines === 3 ? "line-clamp-3" : lines === 4 ? "line-clamp-4" : "line-clamp-6";
  const start = expanded ? 0 : previewStart(text, pattern, lines === 3 ? 36 : 72);
  const shown = start > 0 ? text.slice(start).trimStart() : text;
  return (
    <div className={className}>
      <div
        ref={ref}
        className={cn(
          "whitespace-pre-line wrap-anywhere text-sm leading-relaxed text-foreground",
          !expanded && clampClass,
        )}
      >
        {start > 0 && "… "}
        <Highlight text={shown} pattern={pattern ?? null} saved={saved} offset={text.length - shown.length} />
      </div>
      {overflowing || expanded || start > 0 ? (
        <button
          type="button"
          onClick={() => setExpanded((prev) => !prev)}
          aria-expanded={expanded}
          data-expanded-result={expanded ? expansionKey : undefined}
          className="mt-1 inline-flex min-h-8 items-center gap-1 text-sm font-medium text-primary hover:underline focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
        >
          {expanded ? "Show less" : moreLabel}
          <ChevronDown className={cn("size-3.5", expanded && "rotate-180")} aria-hidden="true" />
        </button>
      ) : null}
    </div>
  );
}
