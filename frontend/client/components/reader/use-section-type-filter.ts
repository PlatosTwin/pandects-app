import { useMemo, useState } from "react";
import type { AgreementSectionIndexItem } from "@shared/transactions";
import { buildSectionTypeOptions } from "@/components/reader/ReaderContents";
import { useTaxonomy } from "@/hooks/use-taxonomy";
import { indexClauseTypePaths } from "@/lib/clause-type-index";

/** The Contents section-type filter: its chips and the sections the chosen type keeps. */
export function useSectionTypeFilter(sectionIndex: AgreementSectionIndexItem[]) {
  // Parent labels for the section-type chips (the index only has leaf labels).
  const { taxonomyTree } = useTaxonomy({ enabled: sectionIndex.length > 0 });
  const [sectionType, setSectionType] = useState("all");

  const clauseTypePathById = useMemo(
    () => (taxonomyTree ? indexClauseTypePaths(taxonomyTree) : {}),
    [taxonomyTree],
  );
  const sectionTypeOptions = useMemo(
    () => buildSectionTypeOptions(sectionIndex, clauseTypePathById),
    [sectionIndex, clauseTypePathById],
  );

  const visibleSectionUuids = useMemo(() => {
    if (sectionType === "all") return null;
    return new Set(
      sectionIndex
        .filter((item) => item.standard_id.includes(sectionType))
        .map((item) => item.section_uuid),
    );
  }, [sectionIndex, sectionType]);

  return { sectionType, setSectionType, sectionTypeOptions, visibleSectionUuids };
}
