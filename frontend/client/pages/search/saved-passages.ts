import { isExcerptLocation } from "@/components/reader/excerpt-location";
import type { Favorite } from "@/lib/favorites-api";
import { collectTextAnchors } from "@/lib/reader-index";
import { parseXMLContent, type XMLNode } from "@/lib/xml-parser";
import type { SectionResultItem } from "./search-ui";

export interface SavedSpan {
  start: number;
  end: number;
}

function normalize(text: string) {
  return text.replace(/\s+/g, " ").trim();
}

/**
 * Section results contain the inner XML. Rebuild the reader's paragraph keys
 * and translate its offsets into the whitespace-collapsed preview. If the two
 * renderings differ, leave the bookmark available without guessing a position.
 */
export function savedSpans(item: SectionResultItem, favorites: readonly Pick<Favorite, "context">[]): SavedSpan[] {
  const { result, text } = item;
  if (!favorites.length || !text || !result.xml || item.redacted) return [];
  const section: XMLNode = {
    type: "tag", tagName: "section", uuid: result.section_uuid, content: "",
    children: parseXMLContent(result.xml),
  };
  const body: XMLNode = { type: "tag", tagName: "body", content: "", children: [section] };
  const { textByKey } = collectTextAnchors([{ type: "tag", content: "", children: [body] }]);
  const starts = new Map<string, number>();
  const paragraphs: string[] = [];
  let cursor = 0;
  for (const [key, raw] of textByKey) {
    const paragraph = normalize(raw);
    if (!paragraph) continue;
    starts.set(key, cursor);
    paragraphs.push(paragraph);
    cursor += paragraph.length + 1;
  }
  if (paragraphs.join("\n") !== text) return [];

  function position(key: string, offset: number) {
    const paragraph = textByKey.get(key);
    const base = starts.get(key);
    if (base === undefined || !paragraph || offset > paragraph.length) return null;
    return base + paragraph.slice(0, offset).trimStart().replace(/\s+/g, " ").length;
  }

  const spans: SavedSpan[] = [];
  for (const { context } of favorites) {
    const location = context?.location;
    if (!isExcerptLocation(location) || typeof context?.quote !== "string" ||
        location.start.kind !== "paragraph" || location.end.kind !== "paragraph") continue;
    const start = position(location.start.key, location.start.offset);
    const end = position(location.end.key, location.end.offset);
    if (start === null || end === null || end <= start) continue;
    if (normalize(text.slice(start, end)) === normalize(context.quote)) spans.push({ start, end });
  }
  return spans.sort((a, b) => a.start - b.start);
}
