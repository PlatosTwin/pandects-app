import { useState, useMemo, useEffect, useId, useRef } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { cn } from "@/lib/utils";
import { decodeXmlEntities } from "@/lib/text-utils";
import { splitSectionHeading } from "@/lib/section-heading";
import { logger } from "@/lib/logger";
import { prefersReducedMotion } from "@/lib/scroll";
import { TOCItem } from "@shared/agreement";
import { inferredNumberNote, type ReaderOutlineNode } from "@/lib/reader-index";

interface TableOfContentsProps {
  xmlContent: string;
  targetSectionUuid?: string;
  /** Scroll-spy id (section uuid or region anchor id) of the current section. */
  activeItemId?: string | null;
  onSectionClick: (sectionUuid: string) => void;
  onAnchorClick?: (anchorId: string) => void;
  className?: string;
  scrollable?: boolean;
  /** Render the "Table of Contents" heading (off when a panel supplies its own). */
  showTitle?: boolean;
  /**
   * When set, only these sections (and the articles that contain them) are
   * listed, fully expanded. Used by the reader's section-type filter.
   */
  visibleSectionUuids?: ReadonlySet<string> | null;
  /** Sections that matched the originating search; marked with a dot. */
  matchedSectionUuids?: ReadonlySet<string> | null;
  /**
   * Smart reader: subsections of a section. The current section lists its
   * subsections under it; other sections stay one line each.
   */
  subsectionsFor?: (sectionUuid: string) => ReaderOutlineNode[];
  onSubsectionClick?: (outlineId: string) => void;
}

function filterTocItems(
  items: TOCItem[],
  visible: ReadonlySet<string>,
): TOCItem[] {
  const result: TOCItem[] = [];
  for (const item of items) {
    const children = item.children ? filterTocItems(item.children, visible) : [];
    const selfVisible = item.sectionUuid != null && visible.has(item.sectionUuid);
    if (selfVisible || children.length > 0) {
      result.push({ ...item, children: item.children ? children : undefined });
    }
  }
  return result;
}

function collectExpandableIds(items: TOCItem[], into: Set<string>): Set<string> {
  for (const item of items) {
    if (item.children && item.children.length > 0) {
      into.add(item.id);
      collectExpandableIds(item.children, into);
    }
  }
  return into;
}

const REGION_ITEMS: Array<{ tagName: string; title: string }> = [
  { tagName: "frontMatter", title: "Front Matter" },
  { tagName: "tableOfContents", title: "Table of Contents" },
  { tagName: "body", title: "Body" },
  { tagName: "sigPages", title: "Signature Pages" },
  { tagName: "backMatter", title: "Back Matter" },
];

const outlineRow =
  "w-full scroll-mt-20 text-left tracking-[-0.011em] transition-colors hover:text-primary focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring max-lg:min-h-11";

export function TableOfContents({
  xmlContent,
  targetSectionUuid,
  activeItemId,
  onSectionClick,
  onAnchorClick,
  className,
  scrollable = true,
  showTitle = true,
  visibleSectionUuids = null,
  matchedSectionUuids = null,
  subsectionsFor,
  onSubsectionClick,
}: TableOfContentsProps) {
  const [expandedItems, setExpandedItems] = useState<Set<string>>(
    () => new Set(["region-body"]),
  );
  const rootRef = useRef<HTMLDivElement>(null);
  const matchNoteId = useId();
  const isPointerOverRef = useRef(false);
  const lastInteractionRef = useRef(0);
  const positionedRef = useRef(false);
  const currentId = activeItemId ?? targetSectionUuid;

  const allTocItems = useMemo(() => {
    return extractTOCFromXML(xmlContent);
  }, [xmlContent]);

  const isFiltered = visibleSectionUuids != null;
  const tocItems = useMemo(
    () =>
      visibleSectionUuids ? filterTocItems(allTocItems, visibleSectionUuids) : allTocItems,
    [allTocItems, visibleSectionUuids],
  );
  // A filtered list is short, so show it fully expanded.
  const filteredExpanded = useMemo(
    () => (isFiltered ? collectExpandableIds(tocItems, new Set()) : null),
    [isFiltered, tocItems],
  );

  // Expand the parents of the target section, and of the active entry, each
  // time the list or that id changes.
  const [expandedForTarget, setExpandedForTarget] = useState<{
    items: TOCItem[];
    id: string | undefined;
  } | null>(null);
  if (
    expandedForTarget === null ||
    expandedForTarget.items !== tocItems ||
    expandedForTarget.id !== targetSectionUuid
  ) {
    setExpandedForTarget({ items: tocItems, id: targetSectionUuid });
    if (targetSectionUuid) {
      setExpandedItems((prev) => {
        const next = new Set(prev);
        findAndExpandParents(tocItems, targetSectionUuid, next);
        return next;
      });
    }
  }
  const [expandedForActive, setExpandedForActive] = useState<{
    items: TOCItem[];
    id: string | null | undefined;
  } | null>(null);
  if (
    expandedForActive === null ||
    expandedForActive.items !== tocItems ||
    expandedForActive.id !== activeItemId
  ) {
    setExpandedForActive({ items: tocItems, id: activeItemId });
    if (activeItemId) {
      setExpandedItems((prev) => {
        const next = new Set(prev);
        findAndExpandParents(tocItems, activeItemId, next);
        return next.size === prev.size ? prev : next;
      });
    }
  }

  // Keep the active entry visible inside the TOC's scroll container, unless
  // the user is interacting with the TOC themselves.
  useEffect(() => {
    if (!currentId) return;
    const root = rootRef.current;
    if (!root) return;
    const button = root.querySelector<HTMLElement>('[aria-current="true"]');
    if (!button) return;
    const keepVisible = (scroller: HTMLElement, smooth: boolean) => {
      // A drawer opens underneath the pointer. Place its current row once
      // before letting a stationary pointer pause subsequent scroll-spy moves.
      if (positionedRef.current && isPointerOverRef.current) return;
      if (Date.now() - lastInteractionRef.current < 1000) return;
      const scrollerRect = scroller.getBoundingClientRect();
      const buttonRect = button.getBoundingClientRect();
      // The sticky article heading can wrap to several lines.
      const heading = button.closest("[data-toc-article]")?.firstElementChild;
      const inset = heading && heading !== button ? heading.getBoundingClientRect().height : 0;
      const top = scrollerRect.top + inset + 8;
      let delta = 0;
      if (!positionedRef.current && button === document.activeElement && buttonRect.bottom > scrollerRect.bottom - 8) {
        delta = buttonRect.top - (top + scrollerRect.bottom - buttonRect.height) / 2;
      } else if (buttonRect.top < top) {
        delta = buttonRect.top - top;
      } else if (buttonRect.bottom > scrollerRect.bottom - 8) {
        delta = buttonRect.bottom - (scrollerRect.bottom - 8);
      }
      if (delta === 0) return;
      scroller.scrollTo({
        top: scroller.scrollTop + delta,
        behavior: smooth && !prefersReducedMotion() ? "smooth" : "auto",
      });
    };
    let observer: ResizeObserver | undefined;
    const frame = requestAnimationFrame(() => {
      const scroller = findScrollContainer(button);
      if (!scroller) return;
      keepVisible(scroller, positionedRef.current);
      positionedRef.current = true;
      // Pinning a passage or loading the type filters can move the active row.
      if (typeof ResizeObserver === "undefined") return;
      let height = scroller.clientHeight;
      let offset = root.offsetTop;
      observer = new ResizeObserver(() => {
        if (height === scroller.clientHeight && offset === root.offsetTop) return;
        height = scroller.clientHeight;
        offset = root.offsetTop;
        keepVisible(scroller, false);
      });
      observer.observe(scroller);
      if (root.parentElement) observer.observe(root.parentElement);
    });
    return () => {
      cancelAnimationFrame(frame);
      observer?.disconnect();
    };
  }, [currentId, expandedItems, tocItems]);

  const markInteraction = () => {
    lastInteractionRef.current = Date.now();
  };

  const toggleExpanded = (itemId: string) => {
    setExpandedItems((prev) => {
      const newSet = new Set(prev);
      if (newSet.has(itemId)) {
        newSet.delete(itemId);
      } else {
        newSet.add(itemId);
      }
      return newSet;
    });
  };

  const renderTOCItem = (item: TOCItem): React.ReactNode => {
    const isExpanded = (filteredExpanded ?? expandedItems).has(item.id);
    const hasChildren = item.children && item.children.length > 0;
    const isArticle = item.id.startsWith("article-");
    const isSection = !isArticle && !item.anchorId;
    const heading = isSection ? splitSectionHeading(item.title) : null;
    const isActive = currentId != null && (item.sectionUuid === currentId || item.anchorId === currentId);
    const isMatched =
      item.sectionUuid != null && matchedSectionUuids?.has(item.sectionUuid) === true;

    return (
      <div
        key={item.id}
        data-toc-article={isArticle ? "" : undefined}
        className={cn("select-none", isArticle && isExpanded && "mb-1.5")}
      >
        <button
          type="button"
          className={cn(
            outlineRow,
            "relative min-h-8 pr-2 text-sm leading-[1.42] text-foreground",
            isSection
              ? ["reader-outline-row", "py-1.5 font-[420] lg:text-[0.83rem]"]
              : "flex items-start gap-1.5 py-2 pl-1 font-medium",
            !hasChildren && !isSection && "pl-6",
            hasChildren && "font-semibold",
            isArticle && "sticky top-0 z-10 bg-[var(--toc-surface,hsl(var(--background)))] font-semibold",
            isMatched && "pr-4",
            isActive && "font-semibold text-primary",
          )}
          onClick={() => {
            if (hasChildren && !isFiltered) {
              toggleExpanded(item.id);
            }
            if (item.sectionUuid) {
              onSectionClick(item.sectionUuid);
            } else if (item.anchorId) {
              onAnchorClick?.(item.anchorId);
            }
          }}
          aria-current={isActive ? "true" : undefined}
          aria-expanded={hasChildren ? isExpanded : undefined}
          aria-describedby={isMatched ? matchNoteId : undefined}
          aria-label={
            item.sectionUuid || item.anchorId
              ? `Go to section: ${item.title}`
              : item.title
          }
        >
          {hasChildren && (isExpanded ? (
            <ChevronDown className="mt-[0.2em] size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
          ) : (
            <ChevronRight className="mt-[0.2em] size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
          ))}
          {heading && (
            <span className={cn("pl-1 text-right text-[0.94em] tabular-nums wrap-anywhere", !isActive && "text-muted-foreground")}>
              {heading.number && `${heading.number.slice(1)} `}
            </span>
          )}
          <span className="min-w-0 wrap-anywhere">
            {heading?.title ?? item.title}
          </span>
          {isMatched ? (
            <span
              className="absolute top-1/2 right-1 size-1.5 -translate-y-1/2 rounded-full bg-vermilion"
              title="Matched"
              aria-hidden="true"
            />
          ) : null}
        </button>

        {hasChildren && isExpanded && item.children!.map(renderTOCItem)}
        {isActive && !isFiltered && item.sectionUuid ? renderSubsections(item.sectionUuid) : null}
      </div>
    );
  };

  const renderSubsections = (sectionUuid: string): React.ReactNode => {
    const subs = subsectionsFor?.(sectionUuid);
    if (!subs || subs.length === 0) return null;
    return (
      <ul aria-label="Subsections">
        {subs.map((sub) => {
          const title = decodeXmlEntities(sub.title);
          const printed = title.match(/^(\([a-z0-9]+\)\s+)(.+)$/i);
          // With no printed words (anonymous mode) the number stands alone; one
          // the filing does not print is bracketed, as an editor's addition.
          const markInferred = !title && sub.inferred;
          return (
            <li key={sub.id}>
              <button
                type="button"
                className={cn(
                  outlineRow,
                  "reader-outline-row",
                  "min-h-6.5 py-1 pr-2 pl-3.5 text-sm text-muted-foreground lg:text-xs",
                )}
                onClick={() => onSubsectionClick?.(sub.id)}
                title={markInferred ? inferredNumberNote(sub.label) : title}
                aria-label={markInferred ? `${sub.label}, number not printed in the filing` : title || undefined}
              >
                <span className="text-right tabular-nums">{printed?.[1]}</span>
                <span className="truncate">
                  {printed?.[2] ?? (title || (markInferred ? `[${sub.label}]` : sub.label))}
                </span>
              </button>
            </li>
          );
        })}
      </ul>
    );
  };

  return (
    // These listeners only observe user activity to pause the auto-scroll
    // nudge; they add no behavior that needs a keyboard equivalent.
    // eslint-disable-next-line jsx-a11y/no-static-element-interactions
    <div
      ref={rootRef}
      className={cn(scrollable && "overflow-y-auto", className)}
      onPointerEnter={() => {
        isPointerOverRef.current = true;
      }}
      onPointerLeave={() => {
        isPointerOverRef.current = false;
      }}
      onPointerDown={markInteraction}
      onWheel={markInteraction}
      onTouchMove={markInteraction}
      onKeyDown={markInteraction}
    >
      <div className={showTitle ? "p-4" : "px-2 pb-4"}>
        {showTitle ? (
          <h2 className="mb-3 text-sm font-medium text-foreground">
            Table of Contents
          </h2>
        ) : null}
        <nav className="reader-outline" aria-label="Agreement table of contents">
          <span hidden id={matchNoteId}>Matched</span>
          {tocItems.length === 0 && isFiltered ? (
            <p className="px-2.5 py-2 text-sm text-muted-foreground">
              No sections of this type.
            </p>
          ) : (
            tocItems.map(renderTOCItem)
          )}
        </nav>
      </div>
    </div>
  );
}

// targetId matches either a section uuid or a region anchor id.
function findAndExpandParents(
  items: TOCItem[],
  targetId: string,
  expandedSet: Set<string>,
): boolean {
  for (const item of items) {
    if (item.sectionUuid === targetId || item.anchorId === targetId) {
      if (item.children && item.children.length > 0) {
        expandedSet.add(item.id);
      }
      return true;
    }

    if (
      item.children &&
      findAndExpandParents(item.children, targetId, expandedSet)
    ) {
      expandedSet.add(item.id);
      return true;
    }
  }
  return false;
}

// The TOC's scroll container differs by surface: the component root when
// scrollable, otherwise an ancestor in the desktop sidebar.
function findScrollContainer(element: HTMLElement): HTMLElement | null {
  let node = element.parentElement;
  while (node) {
    const overflowY = window.getComputedStyle(node).overflowY;
    if (overflowY === "auto" || overflowY === "scroll") return node;
    node = node.parentElement;
  }
  return null;
}

/**
 * Attributes of every `<section>` tag that closes after the last
 * `</article>` (all of them when there is none), in document order. One
 * linear scan: a lookahead for `</article>` per tag cost sections x length.
 */
export function standaloneSectionAttributes(content: string): string[] {
  const lastArticleClose = content.lastIndexOf("</article>");
  const attributes: string[] = [];
  for (const match of content.matchAll(/<section([^>]*)>/g)) {
    if (match.index + match[0].length > lastArticleClose) attributes.push(match[1]);
  }
  return attributes;
}

function extractTOCFromXML(xmlContent: string): TOCItem[] {
  const items: TOCItem[] = [];
  let itemCounter = 0;

  try {
    const bodyMatch = xmlContent.match(/<body[^>]*>(.*?)<\/body>/s);
    const contentToScan = bodyMatch ? bodyMatch[1] : xmlContent;
    const bodyChildren: TOCItem[] = [];

    const articleMatches = contentToScan.matchAll(
      /<article([^>]*)>(.*?)<\/article>/gs,
    );

    for (const articleMatch of articleMatches) {
      const articleAttributes = articleMatch[1];
      const articleContent = articleMatch[2];

      const titleMatch = articleAttributes.match(/title="([^"]*)"/);
      const articleTitle = titleMatch
        ? decodeXmlEntities(titleMatch[1])
        : `Article ${itemCounter + 1}`;

      const uuidMatch = articleAttributes.match(/uuid="([^"]*)"/);
      const articleUuid = uuidMatch ? uuidMatch[1] : undefined;

      const articleItem: TOCItem = {
        id: `article-${itemCounter++}`,
        title: articleTitle,
        level: 1,
        sectionUuid: articleUuid,
        children: [],
      };

      const sectionMatches = articleContent.matchAll(
        /<section([^>]*)>(.*?)<\/section>/gs,
      );

      for (const sectionMatch of sectionMatches) {
        const sectionAttributes = sectionMatch[1];

        const sectionTitleMatch = sectionAttributes.match(/title="([^"]*)"/);
        const sectionTitle = sectionTitleMatch
          ? decodeXmlEntities(sectionTitleMatch[1])
          : `Section ${articleItem.children!.length + 1}`;

        const sectionUuidMatch = sectionAttributes.match(/uuid="([^"]*)"/);
        const sectionUuid = sectionUuidMatch ? sectionUuidMatch[1] : undefined;

        articleItem.children!.push({
          id: `section-${itemCounter++}`,
          title: sectionTitle,
          level: 2,
          sectionUuid: sectionUuid,
        });
      }

      bodyChildren.push(articleItem);
    }

    for (const sectionAttributes of standaloneSectionAttributes(contentToScan)) {
      const titleMatch = sectionAttributes.match(/title="([^"]*)"/);
      const sectionTitle = titleMatch
        ? decodeXmlEntities(titleMatch[1])
        : `Section ${itemCounter + 1}`;

      const uuidMatch = sectionAttributes.match(/uuid="([^"]*)"/);
      const sectionUuid = uuidMatch ? uuidMatch[1] : undefined;

      bodyChildren.push({
        id: `standalone-section-${itemCounter++}`,
        title: sectionTitle,
        level: 1,
        sectionUuid: sectionUuid,
      });
    }

    for (const region of REGION_ITEMS) {
      if (!xmlContent.includes(`<${region.tagName}`)) continue;

      items.push({
        id: `region-${region.tagName}`,
        title: region.title,
        level: 1,
        anchorId: `agreement-region-${region.tagName}`,
        children: region.tagName === "body" ? bodyChildren : undefined,
      });
    }

    if (items.length === 0) return bodyChildren;
  } catch (error) {
    logger.error("Error parsing XML for TOC:", error);
    // Return a basic structure if parsing fails
    return [
      {
        id: "error-item",
        title: "Unable to parse document structure",
        level: 1,
      },
    ];
  }

  return items;
}
