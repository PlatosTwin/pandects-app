import type { ReactNode } from "react";
import { anchorText } from "@/lib/reader-index";
import type { XMLNode } from "@/lib/xml-parser";

export type Hit = { start: number; end: number };
export type SectionHits = ReadonlyMap<XMLNode, Hit[]>;

/** Reuse offsets when stepping between matches or expanding a section. */
export function createSectionMatcher(pattern: RegExp) {
  const cache = new WeakMap<XMLNode, SectionHits>();
  return (section: XMLNode) => {
    const existing = cache.get(section);
    if (existing) return existing;
    const hits = sectionHits(section, pattern);
    cache.set(section, hits);
    return hits;
  };
}

/**
 * Match the same paragraph stream as the result preview, then map each hit
 * back to its text nodes. A page break can fall in the middle of a phrase.
 */
function sectionHits(section: XMLNode, pattern: RegExp): SectionHits {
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
  section.children?.forEach(visit);

  const hits = new Map<XMLNode, Hit[]>();
  let first = 0;
  for (const match of text.matchAll(pattern)) {
    const end = match.index + match[0].length;
    while (first < leaves.length && leaves[first].end <= match.index) first++;
    for (let i = first; i < leaves.length && leaves[i].start < end; i++) {
      const leaf = leaves[i];
      const ranges = hits.get(leaf.node) ?? [];
      ranges.push({
        start: Math.max(match.index, leaf.start) - leaf.start,
        end: Math.min(end, leaf.end) - leaf.start,
      });
      hits.set(leaf.node, ranges);
    }
  }
  return hits;
}

/** Keep a link or defined term whole, even when a match crosses its edge. */
export function markedSlice(text: string, hits: Hit[] | undefined, start = 0, end = text.length): ReactNode {
  if (!hits) return text.slice(start, end);
  const parts: ReactNode[] = [];
  let cursor = start;
  for (const hit of hits) {
    if (hit.start >= end) break;
    if (hit.end <= start) continue;
    const from = Math.max(start, hit.start);
    if (cursor < from) parts.push(text.slice(cursor, from));
    cursor = Math.min(end, hit.end);
    parts.push(<mark key={from} className="search-hit">{text.slice(from, cursor)}</mark>);
  }
  if (cursor < end) parts.push(text.slice(cursor, end));
  return parts;
}
