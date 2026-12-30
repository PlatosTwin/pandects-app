import type { ReactNode } from "react";
import { anchorText } from "@/lib/reader-index";
import { sourceMatches } from "@/lib/normalized-matches";
import type { XMLNode } from "@/lib/xml-parser";

export type Hit = { start: number; end: number };
export type SectionHits = ReadonlyMap<XMLNode, Hit[]>;

/** Reuse offsets when stepping between matches or expanding a section. */
export function createSectionMatcher(pattern: RegExp) {
  const cache = new WeakMap<XMLNode, SectionHits>();
  return (section: XMLNode) => {
    const existing = cache.get(section);
    if (existing) return existing;
    const hits = mapTextHits(section.children ?? [], text =>
      Array.from(sourceMatches(text, pattern), match => ({ start: match.index, end: match.index + match[0].length })),
    );
    cache.set(section, hits);
    return hits;
  };
}

/**
 * Match the same paragraph stream as the result preview, then map each hit
 * back to its text nodes. A page break can fall in the middle of a phrase.
 */
export function mapTextHits<T extends Hit>(nodes: XMLNode[], match: (text: string) => T[]) {
  const leaves: { node: XMLNode; start: number; end: number }[] = [];
  let text = "";
  const visit = (node: XMLNode) => {
    if (node.type === "text") {
      const start = text.length;
      text += anchorText(node.content);
      leaves.push({ node, start, end: text.length });
      text += " ";
    } else if (node.tagName && !["pageUUID", "page", "metadata", "section"].includes(node.tagName)) {
      node.children?.forEach(visit);
    }
  };
  nodes.forEach(visit);

  const hits = new Map<XMLNode, (T & { continuation: boolean })[]>();
  let first = 0;
  for (const hit of match(text)) {
    while (first < leaves.length && leaves[first].end <= hit.start) first++;
    for (let i = first; i < leaves.length && leaves[i].start < hit.end; i++) {
      const leaf = leaves[i];
      const ranges = hits.get(leaf.node) ?? [];
      ranges.push({
        ...hit,
        start: Math.max(hit.start, leaf.start) - leaf.start,
        end: Math.min(hit.end, leaf.end) - leaf.start,
        continuation: i > first,
      });
      hits.set(leaf.node, ranges);
    }
  }
  return hits;
}

export function searchMark(_hit: Hit, from: number, content: string) {
  return <mark key={from} className="search-hit">{content}</mark>;
}

/** Keep a link or defined term whole, even when a match crosses its edge. */
export function markedSlice<T extends Hit>(
  text: string,
  hits: T[] | undefined,
  start = 0,
  end = text.length,
  mark: (hit: T, from: number, content: string) => ReactNode = searchMark,
): ReactNode {
  if (!hits) return text.slice(start, end);
  const parts: ReactNode[] = [];
  let cursor = start;
  for (const hit of hits) {
    if (hit.start >= end) break;
    if (hit.end <= start) continue;
    const from = Math.max(start, hit.start);
    if (cursor < from) parts.push(text.slice(cursor, from));
    cursor = Math.min(end, hit.end);
    parts.push(mark(hit, from, text.slice(from, cursor)));
  }
  if (cursor < end) parts.push(text.slice(cursor, end));
  return parts;
}
