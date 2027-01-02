import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import type { components } from "@shared/api.gen";
import type { AgreementSectionIndexItem } from "@shared/transactions";
import { parseSearchMode, parseTextMatchMode } from "@shared/search";
import { apiGet } from "@/lib/api/client";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";
import { decodeXmlEntities } from "@/lib/text-utils";
import { parseXMLContent, type XMLNode } from "@/lib/xml-parser";
import { originSearchParams, type AgreementOrigin } from "@/lib/agreement-links";
import { KEYWORD_SEARCH_SUPPORT } from "@/lib/search-configs";
import { KEYWORD_MATCH_URL_PARAM, KEYWORD_URL_PARAM } from "@/lib/url-params";
import { keywordHighlightPattern } from "@/pages/search/Highlight";
import { validateKeywordQuery } from "@/pages/search/keyword-query";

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

function nodeText(node: XMLNode, limit?: number): string {
  if (node.type === "text") return decodeXmlEntities(node.content);
  return (node.children ?? []).slice(0, limit).map(child => nodeText(child)).join(" ");
}

// The ETL indexes definitions before Article 1 without adding a heading
// to the XML. Locate the served fragment among the body's original children.
function locateDefinitions(xml: string, fragment: string, uuid: string, title: string) {
  const prefix = /<body\b[^>]*>([\s\S]*?)<article\b/.exec(xml)?.[1];
  if (!prefix) return null;
  const body = parseXMLContent(prefix);
  const definitions = parseXMLContent(fragment);
  const last = definitions.at(-1);
  if (!last || !definitions.some(node => nodeText(node).trim())) return null;
  // The ETL trims any agreement opening nested in the final definition.
  const lastChildCount = last.tagName === "definition" ? last.children?.length : undefined;
  const start = body.findIndex((_, i) => definitions.every((node, offset) => {
    const source = body[i + offset];
    if (!source || source.tagName !== node.tagName) return false;
    return nodeText(source, node === last ? lastChildCount : undefined) === nodeText(node);
  }));
  return start < 0 ? null : { uuid, title, start, length: definitions.length, lastChildCount };
}

export type DefinitionBlock = NonNullable<ReturnType<typeof locateDefinitions>>;

/**
 * The originating search's matched sections that this document holds, plus
 * the focus section, in document order. Labeled definitions without a heading
 * are located as well, so that Contents can list them under their labels.
 */
export function useSearchMatches(
  xml: string | null,
  searchMatches: { sectionUuids: string[] } | undefined,
  focusSectionUuid: string | null | undefined,
  origin: AgreementOrigin | null,
  agreementUuid: string,
  sectionIndex: AgreementSectionIndexItem[],
) {
  // Available before the scoped search returns, even on a cold deep link.
  const searchPattern = useMemo(() => {
    const params = originSearchParams(origin);
    if (!params || !KEYWORD_SEARCH_SUPPORT[parseSearchMode(params.get("mode"))]) return null;
    const query = params.get(KEYWORD_URL_PARAM);
    const match = parseTextMatchMode(params.get(KEYWORD_MATCH_URL_PARAM));
    return query && !validateKeywordQuery(query, match) ? keywordHighlightPattern(query, match) : null;
  }, [origin]);
  const headings = useMemo(
    () => (xml ? indexDocumentSections(xml) : new Map<string, DocSectionInfo>()),
    [xml],
  );
  const uuid = xml ? sectionIndex.find(row =>
    row.article_order === null && row.section_order === null && !row.section_title &&
    !headings.has(row.section_uuid) &&
    (row.standard_id.length > 0 || row.section_uuid === focusSectionUuid || searchMatches?.sectionUuids.includes(row.section_uuid)),
  )?.section_uuid : undefined;
  const { data } = useQuery({
    queryKey: keys.sections.detail(uuid),
    enabled: !IS_SERVER_RENDER && !!uuid,
    queryFn: ({ signal }) => apiGet<components["schemas"]["SectionResponse"]>(
      `v1/sections/${encodeURIComponent(uuid!)}`, undefined, { signal },
    ),
    staleTime: 5 * 60 * 1000,
  });
  const definitions = useMemo(() => {
    if (!xml || !uuid || data?.section_uuid !== uuid) return null;
    if (data.agreement_uuid.toLowerCase() !== agreementUuid.toLowerCase()) return null;
    return locateDefinitions(xml, data.xml, uuid, data.article_title || "Definitions");
  }, [agreementUuid, data, uuid, xml]);
  const docSections = useMemo(() => {
    if (!definitions) return headings;
    return new Map(headings).set(definitions.uuid, { title: definitions.title, order: -1 });
  }, [headings, definitions]);

  // A section without a heading is only in the index.
  const focusMissing = !!focusSectionUuid && sectionIndex.length > 0 && !docSections.has(focusSectionUuid) &&
    !sectionIndex.some((row) => row.section_uuid === focusSectionUuid);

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
  return { docSections, matchedUuids, matchedSet, searchPattern, definitions, focusMissing };
}
