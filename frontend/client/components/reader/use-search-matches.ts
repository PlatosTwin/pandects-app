import { useMemo } from "react";

interface DocSectionInfo {
  title: string;
  order: number;
}

const HEADING_TAG_RE = /<(article|section)\b([^>]*)>/g;
const UUID_ATTR_RE = /\buuid="([^"]*)"/;
const TITLE_ATTR_RE = /\btitle="([^"]*)"/;

/** uuid -> title + document order for every article/section in the XML. */
function indexDocumentSections(xml: string): Map<string, DocSectionInfo> {
  const map = new Map<string, DocSectionInfo>();
  let order = 0;
  for (const match of xml.matchAll(HEADING_TAG_RE)) {
    const uuid = match[2].match(UUID_ATTR_RE)?.[1];
    if (!uuid || map.has(uuid)) continue;
    map.set(uuid, { title: match[2].match(TITLE_ATTR_RE)?.[1] ?? "", order: order++ });
  }
  return map;
}

/**
 * The originating search's matched sections that this document holds, plus
 * the focus section, in document order. `total` counts matches the search
 * found beyond the ones loaded (`hasMore`).
 */
export function useSearchMatches(
  xml: string | null,
  searchMatches: { sectionUuids: string[]; totalCount: number } | undefined,
  focusSectionUuid: string | null | undefined,
) {
  const docSections = useMemo(
    () => (xml ? indexDocumentSections(xml) : new Map<string, DocSectionInfo>()),
    [xml],
  );

  const matchedUuids = useMemo(() => {
    const fromSearch = (searchMatches?.sectionUuids ?? []).filter((uuid) =>
      docSections.has(uuid),
    );
    const list = new Set(fromSearch);
    if (focusSectionUuid && docSections.has(focusSectionUuid)) list.add(focusSectionUuid);
    return Array.from(list).sort(
      (a, b) => (docSections.get(a)?.order ?? 0) - (docSections.get(b)?.order ?? 0),
    );
  }, [docSections, focusSectionUuid, searchMatches]);
  const matchedSet = useMemo(() => new Set(matchedUuids), [matchedUuids]);
  const matchTotal = Math.max(matchedUuids.length, searchMatches?.totalCount ?? 0);
  const matchHasMore = matchTotal > matchedUuids.length;

  return { docSections, matchedUuids, matchedSet, matchTotal, matchHasMore };
}
