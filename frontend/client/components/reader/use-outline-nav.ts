import { useCallback, useMemo } from "react";
import { outlineNodeName } from "@/components/reader/ReaderOverlayLayer";
import { outlineTrail, type ReaderOverlay } from "@/lib/reader-index";
import { decodeXmlEntities } from "@/lib/text-utils";

/**
 * Outline lookups for the header breadcrumb (the trail to the section the
 * scroll-spy says is current) and the subsection rows of the Contents list.
 */
export function useOutlineNav(overlay: ReaderOverlay | null, spyActiveId: string | null) {
  const breadcrumb = useMemo(() => {
    const node = spyActiveId ? overlay?.outlineByUuid.get(spyActiveId) : undefined;
    if (!overlay || !node) return null;
    return outlineTrail(overlay, node.id).map((item) => ({
      id: item.id,
      text:
        item.kind === "article"
          ? outlineNodeName(item)
          : decodeXmlEntities(item.title) || outlineNodeName(item),
    }));
  }, [overlay, spyActiveId]);

  const subsectionsFor = useCallback(
    (sectionUuid: string) =>
      (overlay?.outlineByUuid.get(sectionUuid)?.children ?? []).filter(
        (child) => child.kind === "sub",
      ),
    [overlay],
  );

  return { breadcrumb, subsectionsFor };
}
