import { createContext, memo, useCallback, useContext, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { cn } from "@/lib/utils";
import { decodeXmlEntities } from "@/lib/text-utils";
import { splitSectionHeading } from "@/lib/section-heading";
import { sourceMatches } from "@/lib/normalized-matches";
import "./reader/reader.css";
import { decorateReadingText } from "@/components/reader/reading-text";
import type { ReadingOptions } from "@/components/reader/reader-preferences";
import {
  TOC_SUBENTRY_START_RE,
  agreementTocRows,
} from "@/lib/agreement-toc-text";
import { createSectionMatcher, mapTextHits, markedSlice, type SectionHits } from "@/components/reader/search-highlights";
import {
  buildFindPatterns,
  combineHits,
  findRanges,
  readerMark,
  type FindHit,
  type FindPattern,
  type FindTerm,
  renderFindHighlights,
} from "@/components/reader/find-highlight";
import {
  buildXmlTreeIndex,
  findFirstTagNode,
  parseXMLContent,
  setsAgreeWithin,
  type XMLNode,
  type XmlNodeMeta,
} from "@/lib/xml-parser";
import {
  anchorText,
  buildReaderOverlay,
  collectTextAnchors,
  isLinkedXref,
  tocEntryOutlineId,
  type OverlayRange,
  type ReaderIndex,
  type ReaderOverlay,
} from "@/lib/reader-index";
import type { TermHighlightMode } from "@/components/reader/reader-preferences";
import type { DefinitionBlock } from "@/components/reader/use-search-matches";

interface XMLRendererProps {
  xmlContent: string;
  definitions?: DefinitionBlock | null;
  className?: string;
  isMobile?: boolean;
  showBodyOnly?: boolean;
  /**
   * Find-in-document terms, selected term first. Every hit in rendered text and headings is
   * wrapped in `<mark data-find-hit>`.
   */
  findTerms?: readonly FindTerm[];
  /**
   * While the panel is open, sections render expanded so every hit is in the
   * DOM, and find marks replace links and the originating search's marks.
   */
  findOpen?: boolean;
  /** Keyword search marks are distinct from the reader's own Find results. */
  searchPattern?: RegExp | null;
  /** Sections that matched the originating search. */
  matchedSectionUuids?: ReadonlySet<string> | null;
  /** The match the reader is focused on (stronger marker). */
  currentMatchUuid?: string | null;
  /**
   * Expand the collapsed ancestors of `uuid`. Bump `seq` to re-request the
   * same section after the user collapsed it again.
   */
  revealRequest?: { uuid: string; seq: number } | null;
  /** Per-section heading actions (`<section>` nodes only). Must be stable. */
  renderSectionActions?: (section: { uuid: string; title: string }) => ReactNode;
  /**
   * Smart-reader index for this XML. Term uses and
   * cross-references render as `.reader-term` / `.reader-xref` spans; the
   * reader handles their events by delegation.
   */
  readerIndex?: ReaderIndex | null;
  termMode?: TermHighlightMode;
  readingOptions?: ReadingOptions;
  /** Called with the overlay built from `readerIndex` (null without one). */
  onOverlayChange?: (overlay: ReaderOverlay | null) => void;
}

const EMPTY_SET: ReadonlySet<string> = new Set<string>();

const AGREEMENT_REGION_LABELS = new Map([
  ["frontMatter", "Front matter"],
  ["tableOfContents", "Table of contents"],
  ["body", "Body"],
  ["sigPages", "Signature pages"],
  ["backMatter", "Back matter"],
]);

// Props shared by every node in the tree. `meta` is recreated only when the
// document (or showBodyOnly) changes, and `onToggleCollapse` is stable, so
// the memo comparator only has to reason about the three stateful props.
interface SharedNodeProps {
  isMobile: boolean;
  meta: Map<XMLNode, XmlNodeMeta>;
  collapsedTags: ReadonlySet<string>;
  onToggleCollapse: (tagId: string) => void;
  findPatterns: FindPattern[] | null;
  findOpen: boolean;
  matchSection: ((section: XMLNode) => SectionHits) | null;
  hits?: SectionHits;
  /** Nodes whose subtree contains a hit for `findPatterns` (see collectFindHitNodes). */
  findHitNodes: ReadonlyMap<XMLNode, FindHit[]>;
  matchedSectionUuids: ReadonlySet<string>;
  currentMatchUuid: string | null;
  renderSectionActions?: (section: { uuid: string; title: string }) => ReactNode;
  overlay: ReaderOverlay | null;
  /** Paragraph keys also locate pins before the reader index loads. */
  anchorKeys: Map<XMLNode, string>;
  termMode: TermHighlightMode;
  readingOptions?: ReadingOptions;
}

interface XMLNodeViewProps extends SharedNodeProps {
  node: XMLNode;
  index: number;
  depth: number;
  siblings: XMLNode[];
  parentTagName?: string;
}

function renderNodeList(
  children: XMLNode[] | undefined,
  depth: number,
  parentTagName: string | undefined,
  shared: SharedNodeProps,
) {
  return children?.map((child, childIndex) => (
    <XMLNodeView
      key={
        child.type === "text"
          ? `${depth}-${childIndex}-text`
          : (shared.meta.get(child)?.tagId ?? childIndex)
      }
      node={child}
      index={childIndex}
      depth={depth}
      siblings={children}
      parentTagName={parentTagName}
      {...shared}
    />
  ));
}

function renderAgreementTableOfContents(
  children: XMLNode[] | undefined,
  shared: SharedNodeProps,
) {
  const rows = agreementTocRows(children);

  if (rows.length === 0) {
    return renderNodeList(children, 0, "tableOfContents", shared);
  }

  return (
    <div
      className="space-y-1.5"
      role="list"
      aria-label="Agreement table of contents entries"
    >
      {rows.map((row, rowIndex) => {
        // Definitions can stand in this block, and their links need a target.
        const anchor = row.source && shared.anchorKeys.get(row.source);
        if (row.kind === "heading") {
          return (
            <div
              key={`toc-heading-${rowIndex}`}
              data-anchor={anchor}
              className="pt-4 text-center text-xs font-semibold uppercase tracking-[0.2em] text-muted-foreground first:pt-0"
            >
              {renderFindHighlights(row.text, shared.findPatterns)}
            </div>
          );
        }

        const isSubentry = TOC_SUBENTRY_START_RE.test(row.text);
        const isArticle = /^ARTICLE\b/i.test(row.text);
        // Smart reader: an entry that names an article or section links to it.
        const outlineId = shared.overlay ? tocEntryOutlineId(shared.overlay, row.text) : null;
        const entryText = renderFindHighlights(row.text, shared.findPatterns);

        return (
          <div
            key={`toc-entry-${rowIndex}`}
            data-anchor={anchor}
            role="listitem"
            className={cn(
              "flex items-baseline gap-4 py-0.5",
              isSubentry ? "pl-4 sm:pl-6" : "pt-2 first:pt-0",
            )}
          >
            <span
              className={cn(
                "min-w-0 flex-1 wrap-break-word wrap-anywhere",
                isArticle && "font-medium tracking-[0.02em]",
              )}
            >
              {outlineId ? (
                <a
                  href={`#${encodeURIComponent(outlineId)}`}
                  className="reader-toc-link"
                  data-outline-id={outlineId}
                >
                  {entryText}
                </a>
              ) : (
                entryText
              )}
            </span>
            {row.pageNumber ? (
              <span className="w-10 shrink-0 text-right tabular-nums text-muted-foreground">
                {row.pageNumber}
              </span>
            ) : null}
          </div>
        );
      })}
    </div>
  );
}

// Even sections without hits stay open. Notify their toggles without
// re-rendering the entire memoized document on each keystroke.
const FindActive = createContext(false);

function CollapseToggle({
  collapsed,
  onToggle,
}: {
  collapsed: boolean;
  onToggle: () => void;
}) {
  const finding = useContext(FindActive);
  return (
    <button
      type="button"
      disabled={finding}
      title={finding ? "Close Find to collapse sections" : undefined}
      onClick={onToggle}
      data-collapse-toggle="true"
      className="inline-flex min-h-8 min-w-8 items-center justify-center rounded-md p-0.5 text-muted-foreground transition-colors enabled:hover:text-foreground disabled:opacity-50 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background sm:min-h-0 sm:min-w-0"
      aria-expanded={!collapsed}
      aria-label={collapsed ? "Expand section" : "Collapse section"}
    >
      {collapsed ? (
        <ChevronRight className="w-4 h-4" aria-hidden="true" />
      ) : (
        <ChevronDown className="w-4 h-4" aria-hidden="true" />
      )}
    </button>
  );
}

function XMLNodeViewInner(props: XMLNodeViewProps): ReactNode {
  const {
    node,
    index,
    depth,
    siblings,
    parentTagName,
    isMobile,
    meta,
    collapsedTags,
    onToggleCollapse,
    findPatterns,
    findOpen,
    matchSection,
    hits,
    findHitNodes,
    matchedSectionUuids,
    currentMatchUuid,
    renderSectionActions,
    overlay,
    anchorKeys,
    termMode,
    readingOptions,
  } = props;

  if (node.type === "text") {
    const text = anchorText(node.content);
    const marks = combineHits(findHitNodes.get(node), hits?.get(node));
    const rendered = markedSlice(text, marks, 0, text.length, readerMark);
    return (
      <span
        className={cn(
          isMobile
            ? "whitespace-pre-line wrap-break-word wrap-anywhere"
            : "whitespace-pre-wrap wrap-break-word wrap-anywhere",
        )}
      >
        {parentTagName === "text" ? decorateReadingText(text, rendered, readingOptions) : rendered}
      </span>
    );
  }

  const nodeMeta = meta.get(node);
  if (!nodeMeta) return null;

  const { tagId } = nodeMeta;
  const sectionUuid =
    node.tagName === "article" || node.tagName === "section"
      ? node.uuid
      : undefined;
  const isCollapsed = collapsedTags.has(tagId);

  const dataAttributes = sectionUuid
    ? { "data-section-uuid": sectionUuid }
    : {};

  const shared: SharedNodeProps = {
    isMobile,
    meta,
    collapsedTags,
    onToggleCollapse,
    findPatterns,
    findOpen,
    matchSection,
    hits,
    findHitNodes,
    matchedSectionUuids,
    currentMatchUuid,
    renderSectionActions,
    overlay,
    anchorKeys,
    termMode,
    readingOptions,
  };

  if (node.tagName === "metadata") {
    return null;
  }

  if (node.tagName === "text") {
    // Text renders without its tags. With a reader index the leading text
    // gets its term and cross-reference spans, except in a paragraph with a hit
    // while the find panel is open (a match then keeps one outline). Ask about
    // this paragraph only: the memo skips the ones without a hit.
    const anchor = anchorKeys.get(node);
    const ranges = anchor && !(findOpen && findHitNodes.has(node)) ? overlay?.rangesByKey.get(anchor) : undefined;
    const [first, ...rest] = node.children ?? [];
    const paragraph = cn(
      "my-3 leading-relaxed last:mb-0",
      parentTagName === "section" && "first:mt-2",
      first?.type === "text" && /^\s*\((?:[a-z]|\d{1,3}|[ivx]{2,5})\)\s/i.test(first.content) &&
        "pl-[1.75em] -indent-[1.75em]",
    );
    if (ranges && first?.type === "text") {
      const text = anchorText(first.content);
      const marks = combineHits(findHitNodes.get(first), hits?.get(first));
      const slice: TextSlice = (start, end) => markedSlice(text, marks, start, end, readerMark);
      const rendered = renderOverlayText(text, ranges, overlay!, termMode, slice);
      return (
        <div className={paragraph} data-anchor={anchor}>
          <span
            className={
              isMobile
                ? "whitespace-pre-line wrap-break-word wrap-anywhere"
                : "whitespace-pre-wrap wrap-break-word wrap-anywhere"
            }
          >
            {decorateReadingText(text, rendered, readingOptions)}
          </span>
          {renderNodeList(rest, depth + 1, node.tagName, shared)}
        </div>
      );
    }
    return (
      <div className={paragraph} data-anchor={anchor}>
        {renderNodeList(node.children, depth + 1, node.tagName, shared)}
      </div>
    );
  }

  if (node.tagName) {
    const regionLabel = AGREEMENT_REGION_LABELS.get(node.tagName);
    if (regionLabel) {
      return (
        <section
          id={`agreement-region-${node.tagName}`}
          data-reader-region={node.tagName}
          className="scroll-mt-3"
        >
          <div className="my-8 flex items-center gap-4" aria-hidden="true" data-reader-ui="">
            <div className="h-px flex-1 bg-border" />
            <div className="text-sm font-medium text-muted-foreground">
              {regionLabel}
            </div>
            <div className="h-px flex-1 bg-border" />
          </div>
          <div className="min-w-0">
            {node.tagName === "tableOfContents"
              ? renderAgreementTableOfContents(node.children, shared)
              : renderNodeList(node.children, depth + 1, node.tagName, shared)}
          </div>
        </section>
      );
    }
  }

  // Handle pageUUID and page tags - render page separators
  if (node.tagName === "pageUUID" || node.tagName === "page") {
    if (node.tagName === "page") return null;
    if (isAdjacentToAgreementRegionBreak(siblings, index)) return null;
    if (isAgreementRegionBoundaryPageBreak(siblings, index, parentTagName)) {
      return null;
    }

    return (
      <div className="my-5 border-t border-border" aria-hidden="true" />
    );
  }

  if (node.tagName === "readerDefinitions" && node.uuid) {
    const current = node.uuid === currentMatchUuid;
    const matched = current || matchedSectionUuids.has(node.uuid);
    shared.hits = matched ? matchSection?.(node) : undefined;
    return (
      <div data-section-uuid={node.uuid} data-matched={current ? "current" : matched ? "true" : undefined}>
        {renderNodeList(node.children, depth + 1, node.tagName, shared)}
      </div>
    );
  }

  if (node.tagName === "article" || node.tagName === "section") {
    const title =
      node.title !== undefined
        ? decodeXmlEntities(node.title)
        : `${node.tagName} ${index + 1}`;

    const isSection = node.tagName === "section";
    const HeadingTag = isSection ? "h3" : "h2";
    const isCurrentMatch = sectionUuid != null && currentMatchUuid === sectionUuid;
    const isMatched = isCurrentMatch || (sectionUuid != null && matchedSectionUuids.has(sectionUuid));
    const split = isSection ? splitSectionHeading(title) : { number: "", title };
    const prefixLength = title.length - split.title.length;
    // Only expand the printed prefix when a Find hit starts inside it.
    const showPrefix = prefixLength > 0 && findPatterns?.some(({ regex }) =>
      (sourceMatches(title, regex).next().value?.index ?? title.length) < prefixLength,
    );
    const heading = showPrefix ? { number: "", title } : split;
    shared.hits = isMatched ? matchSection?.(node) : undefined;

    return (
      <div
        className={cn("@container relative mb-6 scroll-mt-7", isSection ? "mt-6" : "mt-11")}
        {...dataAttributes}
        data-printed-prefix={prefixLength ? title.slice(0, prefixLength) : undefined}
        data-compact-prefix={split.number || undefined}
        data-prefix-expanded={showPrefix ? "" : undefined}
        data-article-header={isSection ? undefined : "true"}
        data-matched={isCurrentMatch ? "current" : isMatched ? "true" : undefined}
      >
        <div className="grid grid-cols-[auto_minmax(0,1fr)] items-start gap-x-2">
          {/* Center the full tap target on the first line, even when the number stacks above the title. */}
          <div className={cn(
            "flex items-center",
            heading.number ? "h-5 @md:h-7" : "h-7",
            isMatched && !heading.number && "mt-2.5",
          )}>
            <CollapseToggle
              collapsed={isCollapsed}
              onToggle={() => onToggleCollapse(tagId)}
            />
          </div>
          <div className="group/heading flex min-w-0 flex-1 items-start gap-2" data-section-heading="">
            <HeadingTag
              aria-label={heading.number ? title : undefined}
              className={cn(
                "min-w-0 flex-1 font-semibold tracking-tight wrap-anywhere text-foreground",
                isSection ? "text-lg" : "text-xl",
                heading.number && "grid items-baseline @md:grid-cols-[4.5rem_minmax(0,1fr)]",
              )}
            >
              {heading.number || isMatched ? (
                <span
                  aria-hidden="true"
                  className={cn(
                    "flex items-center gap-2 text-sm font-medium text-muted-foreground tabular-nums",
                    heading.number && "mb-1.5 @md:mb-0 @md:flex-col-reverse @md:items-start @md:gap-1 @md:pr-3",
                    !heading.number && "mb-2",
                    isMatched && "before:h-0.5 before:w-6 before:bg-primary/40",
                    isCurrentMatch && "text-foreground before:bg-vermilion",
                  )}
                >
                  {heading.number}
                </span>
              ) : null}
              {heading.number
                ? <span>{renderFindHighlights(heading.title, findPatterns)}</span>
                : renderFindHighlights(heading.title, findPatterns)}
            </HeadingTag>
            {isMatched ? (
              <span className="sr-only" data-reader-ui="">{isCurrentMatch ? "Current match" : "Matched"}</span>
            ) : null}
            {isSection && sectionUuid && renderSectionActions
              ? renderSectionActions({ uuid: sectionUuid, title })
              : null}
          </div>
          {!isCollapsed && node.children && node.children.length > 0 && (
            <div
              className={cn(
                "agreement-children col-span-2 min-w-0",
                isSection && "@md:col-span-1 @md:col-start-2",
                heading.number && "@md:pl-[4.5rem]",
              )}
            >
              {renderNodeList(node.children, depth + 1, node.tagName, shared)}
            </div>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="my-1 min-w-0 scroll-mt-3" {...dataAttributes}>
      {renderNodeList(node.children, depth + 1, node.tagName, shared)}
    </div>
  );
}

type TextSlice = (start: number, end: number) => ReactNode;

function renderOverlayText(
  text: string,
  ranges: OverlayRange[],
  overlay: ReaderOverlay,
  termMode: TermHighlightMode,
  slice: TextSlice,
): ReactNode[] {
  const out: ReactNode[] = [];
  let cursor = 0;
  for (const range of ranges) {
    let element: ReactNode = null;
    if (range.kind === "xref") {
      if (isLinkedXref(range.xref)) {
        element = (
          <a
            key={range.start}
            href={`#${encodeURIComponent(range.xref.target!)}`}
            className="reader-xref"
            data-xref-index={range.index}
          >
            {slice(range.start, range.end)}
          </a>
        );
      }
    } else if (termMode !== "off") {
      const term = overlay.termsById.get(range.termId);
      if (term && (termMode === "all" || term.confidence !== "low")) {
        element = (
          <span key={range.start} className="reader-term" data-term-id={range.termId}
            role="button" aria-haspopup="dialog" tabIndex={-1}>
            {slice(range.start, range.end)}
          </span>
        );
      }
    }
    if (!element) continue;
    if (range.start > cursor) out.push(slice(cursor, range.start));
    out.push(element);
    cursor = range.end;
  }
  if (cursor < text.length) out.push(slice(cursor, text.length));
  return out;
}

/** Index hits on text leaves and mark their ancestors for memo invalidation. */
function collectFindHitNodes(nodes: XMLNode[], patterns: FindPattern[] | null) {
  const hits = new Map<XMLNode, FindHit[]>();
  if (!patterns) return hits;

  // Match adjacent paragraphs as one stream, allowing page markers but
  // stopping at headings, region boundaries, and nested sections.
  const visit = (siblings: XMLNode[]) => {
    let run: XMLNode[] = [];
    const flush = () => {
      if (!run.length) return;
      for (const [node, ranges] of mapTextHits(run, text => findRanges(text, patterns))) {
        hits.set(node, ranges);
      }
      run = [];
    };
    for (const node of siblings) {
      if (node.type === "text" || node.tagName === "text") {
        run.push(node);
      } else if (node.tagName !== "page" && node.tagName !== "pageUUID") {
        flush();
        if (node.tagName !== "metadata" && node.children) visit(node.children);
      }
    }
    flush();
  };
  visit(nodes);

  const markParents = (node: XMLNode): boolean => {
    if (node.type === "text") return hits.has(node);
    let hit = node.title && findRanges(decodeXmlEntities(node.title), patterns).length > 0;
    for (const child of node.children ?? []) {
      if (markParents(child)) hit = true;
    }
    if (hit) hits.set(node, []);
    return !!hit;
  };
  nodes.forEach(markParents);
  return hits;
}

// Skip re-rendering a subtree unless a collapse/match change actually
// touches an id inside it. All identity props are stable per parsed document,
// so a match or collapse change only re-renders the affected paths.
function xmlNodeViewPropsEqual(
  prev: XMLNodeViewProps,
  next: XMLNodeViewProps,
): boolean {
  if (
    prev.node !== next.node ||
    prev.index !== next.index ||
    prev.depth !== next.depth ||
    prev.siblings !== next.siblings ||
    prev.parentTagName !== next.parentTagName ||
    prev.isMobile !== next.isMobile ||
    prev.meta !== next.meta ||
    prev.onToggleCollapse !== next.onToggleCollapse ||
    prev.overlay !== next.overlay ||
    prev.matchSection !== next.matchSection ||
    prev.hits !== next.hits ||
    prev.termMode !== next.termMode ||
    prev.readingOptions !== next.readingOptions
  ) {
    return false;
  }

  if (prev.findPatterns !== next.findPatterns || prev.findOpen !== next.findOpen) {
    // Only subtrees holding a hit for the old or new query re-render, so a
    // query change on a long agreement touches a few paths, not every node.
    if (prev.findHitNodes.has(next.node) || next.findHitNodes.has(next.node)) {
      return false;
    }
    if (next.node.type !== "tag") return true;
  }
  if (next.node.type !== "tag") return true;
  const nodeMeta = next.meta.get(next.node);
  if (!nodeMeta) return false;

  const { subtreeTagIds, subtreeUuids } = nodeMeta;
  if (prev.renderSectionActions !== next.renderSectionActions) return false;
  if (
    prev.currentMatchUuid !== next.currentMatchUuid &&
    ((prev.currentMatchUuid != null && subtreeUuids.has(prev.currentMatchUuid)) ||
      (next.currentMatchUuid != null && subtreeUuids.has(next.currentMatchUuid)))
  ) {
    return false;
  }
  if (
    prev.matchedSectionUuids !== next.matchedSectionUuids &&
    !setsAgreeWithin(prev.matchedSectionUuids, next.matchedSectionUuids, subtreeUuids)
  ) {
    return false;
  }
  if (!setsAgreeWithin(prev.collapsedTags, next.collapsedTags, subtreeTagIds)) {
    return false;
  }
  return true;
}

const XMLNodeView = memo(XMLNodeViewInner, xmlNodeViewPropsEqual);

export function XMLRenderer({
  xmlContent,
  definitions,
  className,
  isMobile = false,
  showBodyOnly = false,
  findTerms,
  findOpen = true,
  searchPattern = null,
  matchedSectionUuids,
  currentMatchUuid = null,
  revealRequest = null,
  renderSectionActions,
  readerIndex = null,
  termMode = "distinctive",
  readingOptions,
  onOverlayChange,
}: XMLRendererProps) {
  const [collapsedTags, setCollapsedTags] = useState<Set<string>>(new Set());
  const parsedDocument = useMemo(() => {
    const document = parseXMLContent(xmlContent);
    if (definitions) {
      // A display group, not a section. Paragraphs keep their body/<n> anchors.
      const children = findFirstTagNode(document, "body")?.children;
      if (children) {
        const { start, length, uuid, lastChildCount } = definitions;
        const block = children.slice(start, start + length);
        const trailing = lastChildCount === undefined ? [] : block.at(-1)?.children?.splice(lastChildCount) ?? [];
        children.splice(start, length, {
          type: "tag", tagName: "readerDefinitions", content: "", uuid,
          children: block,
        }, ...trailing);
      }
    }
    return document;
  }, [xmlContent, definitions]);
  const {
    nodes: parsedXML,
    meta,
    uuidPaths,
  } = useMemo(() => {
    const nodes = showBodyOnly
      ? (findFirstTagNode(parsedDocument, "body")?.children ?? parsedDocument)
      : parsedDocument;
    return { nodes, ...buildXmlTreeIndex(nodes) };
  }, [parsedDocument, showBodyOnly]);

  // Anchors follow the whole document, so the body-only view keeps them.
  const anchors = useMemo(() => collectTextAnchors(parsedDocument), [parsedDocument]);
  const overlay = useMemo(
    () => readerIndex ? buildReaderOverlay(readerIndex, anchors) : null,
    [anchors, readerIndex],
  );

  useEffect(() => {
    onOverlayChange?.(overlay);
  }, [onOverlayChange, overlay]);

  // Path-based collapse ids shift when the rendered tree changes, so reset
  // collapse state whenever the document or the body-only view changes.
  const [collapseScope, setCollapseScope] = useState({ xmlContent, showBodyOnly });
  if (collapseScope.xmlContent !== xmlContent || collapseScope.showBodyOnly !== showBodyOnly) {
    setCollapseScope({ xmlContent, showBodyOnly });
    setCollapsedTags(new Set());
  }

  // On a reader jump (TOC, match stepping, deep link) expand any collapsed
  // ancestors so the target actually renders and can be scrolled to.
  // Collapse state for uuid-bearing nodes is keyed by uuid, so deleting the
  // uuids on the root->target path expands every ancestor of the target.
  const revealUuid = revealRequest?.uuid;
  const revealSeq = revealRequest?.seq;
  const [revealed, setRevealed] = useState<{
    uuid: string | undefined;
    seq: number | undefined;
    paths: typeof uuidPaths;
  } | null>(null);
  if (
    revealed === null ||
    revealed.uuid !== revealUuid ||
    revealed.seq !== revealSeq ||
    revealed.paths !== uuidPaths
  ) {
    setRevealed({ uuid: revealUuid, seq: revealSeq, paths: uuidPaths });
    const pathUuids = revealUuid ? (uuidPaths.get(revealUuid) ?? []) : [];
    if (pathUuids.length > 0) {
      setCollapsedTags((prev) => {
        let changed = false;
        const next = new Set(prev);
        for (const uuid of pathUuids) {
          if (next.delete(uuid)) changed = true;
        }
        return changed ? next : prev;
      });
    }
  }

  const matchSection = useMemo(
    () => searchPattern ? createSectionMatcher(searchPattern) : null,
    [searchPattern],
  );
  const findPatterns = useMemo(
    () => buildFindPatterns(findTerms),
    [findTerms],
  );
  const findHitNodes = useMemo(
    () => collectFindHitNodes(parsedXML, findPatterns),
    [findPatterns, parsedXML],
  );

  const toggleCollapse = useCallback((tagId: string) => {
    setCollapsedTags((prev) => {
      const newSet = new Set(prev);
      if (newSet.has(tagId)) {
        newSet.delete(tagId);
      } else {
        newSet.add(tagId);
      }
      return newSet;
    });
  }, []);

  if (parsedXML.length === 0) {
    return (
      <div className={cn("xml-renderer min-w-0 max-w-full", className)}>
        <div className="py-8 text-center" role="alert">
          <p className="font-medium text-destructive">
            Unable to render this document
          </p>
          <p className="mt-1 text-sm text-muted-foreground">
            The document content is empty or could not be parsed.
          </p>
        </div>
      </div>
    );
  }

  const shared: SharedNodeProps = {
    isMobile,
    meta,
    // While the find panel is open every section renders expanded so every hit
    // is in the DOM; the user's collapse state comes back when it closes.
    collapsedTags: findPatterns && findOpen ? EMPTY_SET : collapsedTags,
    onToggleCollapse: toggleCollapse,
    findPatterns,
    findOpen,
    matchSection: findPatterns && findOpen ? null : matchSection,
    findHitNodes,
    matchedSectionUuids: matchedSectionUuids ?? EMPTY_SET,
    currentMatchUuid,
    renderSectionActions,
    overlay,
    anchorKeys: anchors.keyByNode,
    termMode,
    readingOptions,
  };

  return (
    <div className={cn("xml-renderer min-w-0 max-w-full", className)}>
      <FindActive.Provider value={!!findPatterns && findOpen}>
        {renderNodeList(parsedXML, 0, undefined, shared)}
      </FindActive.Provider>
    </div>
  );
}

function isAdjacentToAgreementRegionBreak(
  siblings: XMLNode[],
  index: number,
): boolean {
  return (
    isAgreementRegionNode(siblings[index - 1]) ||
    isAgreementRegionNode(siblings[index + 1])
  );
}

function isAgreementRegionNode(node: XMLNode | undefined): boolean {
  return (
    node?.type === "tag" &&
    (node.tagName ? AGREEMENT_REGION_LABELS.has(node.tagName) : false)
  );
}

function isAgreementRegionBoundaryPageBreak(
  siblings: XMLNode[],
  index: number,
  parentTagName?: string,
): boolean {
  if (!parentTagName || !AGREEMENT_REGION_LABELS.has(parentTagName)) {
    return false;
  }

  const hasPreviousContent = siblings
    .slice(0, index)
    .some(hasSubstantiveReaderContent);
  const hasNextContent = siblings
    .slice(index + 1)
    .some(hasSubstantiveReaderContent);

  return !hasPreviousContent || !hasNextContent;
}

function hasSubstantiveReaderContent(node: XMLNode): boolean {
  if (node.type === "text") return node.content.trim().length > 0;
  if (isPageMarkerNode(node) || node.tagName === "metadata") return false;
  return node.children ? node.children.some(hasSubstantiveReaderContent) : false;
}

function isPageMarkerNode(node: XMLNode): boolean {
  return (
    node.type === "tag" &&
    (node.tagName === "page" || node.tagName === "pageUUID")
  );
}
