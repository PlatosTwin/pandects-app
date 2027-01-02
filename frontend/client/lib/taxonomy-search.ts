import { UNLABELED_GROUP_IDS } from "@/lib/clause-type-index";
import type { ClauseTypeNode, ClauseTypeTree } from "@/lib/clause-types";

type ClauseTypeValue = ClauseTypeTree[keyof ClauseTypeTree];

export type TaxonomyLevel3 = {
  label: string;
  id: string;
};

export type TaxonomyLevel2 = {
  label: string;
  id: string;
  children: TaxonomyLevel3[];
};

export type TaxonomyLevel1 = {
  label: string;
  id: string;
  children: TaxonomyLevel2[];
  /** Level 2 entries that are groups. */
  groupCount: number;
  /** Types at level 2 or 3 (see `isTaxonomyType`). */
  typeCount: number;
};

export type TaxonomySearchEntry = {
  id: string;
  l1: string;
  l2?: string;
  l3?: string;
  l1Id: string;
  l2Id?: string;
  l3Id?: string;
  /** The labels from level 1 down to this entry. */
  pathNormalized: string;
  idNormalized: string;
};

/** Words only: punctuation, dashes, and line breaks separate words like a space. */
export const normalizeForTaxonomySearch = (value: string) =>
  value.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();

/**
 * One match rule for the Taxonomy page, its highlights, and the clause type
 * pickers. It reads normalized text. One typed word can match inside a word.
 * Every other match begins at the start of a word, and spaces do not count for
 * it: "go shop", "goshop", and "Go-Shop" are the same, and "top up" is not in
 * "stop upon". A match cannot end at the first letter of a word that the person
 * did not start, or "mae" is in "ma.equity" and "employees" is in "Employee
 * Stock". Two letters are too few to ignore the spaces: "D&O" is not in
 * "Documents". Null means that the query has no letters or digits.
 */
export function taxonomyPattern(query: string): RegExp | null {
  const words = normalizeForTaxonomySearch(query);
  if (!words) return null;
  const letters = words.replaceAll(" ", "");
  const last = letters.slice(-1);
  const typed = words.includes(" ") ? `\\b${words}` : words;
  const anySpacing = `\\b${[...letters.slice(0, -1)].join(" ?")}(?:${last}| ${last}\\b)`;
  return new RegExp(letters.length > 2 ? `${typed}|${anySpacing}` : typed);
}

/** An entry without children is a type, unless it is a group that has no types yet. */
export const isTaxonomyType = (entry: { id: string; children: readonly unknown[] }) =>
  entry.children.length === 0 && !UNLABELED_GROUP_IDS.has(entry.id);

const toNode = (value: ClauseTypeValue): ClauseTypeNode => value as ClauseTypeNode;

export const buildTaxonomyEntries = (tree: ClauseTypeTree): TaxonomyLevel1[] =>
  Object.entries(tree).map(([l1Label, l1Value]) => {
    const l1Node = toNode(l1Value);
    const l2Tree = l1Node.children ?? {};
    const l2Entries = Object.entries(l2Tree).map(([l2Label, l2Value]) => {
      const l2Node = toNode(l2Value);
      const l3Tree = l2Node.children ?? {};
      const l3Entries = Object.entries(l3Tree).map(([l3Label, l3Value]) => {
        const l3Node = toNode(l3Value);
        return { label: l3Label, id: l3Node.id };
      });
      return { label: l2Label, id: l2Node.id, children: l3Entries };
    });
    const groups = l2Entries.filter((entry) => !isTaxonomyType(entry));
    const groupCount = groups.length;
    const typeCount = groups.reduce(
      (sum, entry) => sum + entry.children.length,
      l2Entries.length - groupCount,
    );
    return {
      label: l1Label,
      id: l1Node.id,
      children: l2Entries,
      groupCount,
      typeCount,
    };
  });

export const buildTaxonomySearchEntries = (
  taxonomyEntries: TaxonomyLevel1[],
): TaxonomySearchEntry[] => {
  const entries: TaxonomySearchEntry[] = [];
  taxonomyEntries.forEach((entry) => {
    entries.push({
      id: entry.id,
      l1: entry.label,
      l1Id: entry.id,
      pathNormalized: normalizeForTaxonomySearch(entry.label),
      idNormalized: normalizeForTaxonomySearch(entry.id),
    });
    entry.children.forEach((child) => {
      entries.push({
        id: child.id,
        l1: entry.label,
        l2: child.label,
        l1Id: entry.id,
        l2Id: child.id,
        pathNormalized: normalizeForTaxonomySearch(`${entry.label} ${child.label}`),
        idNormalized: normalizeForTaxonomySearch(child.id),
      });
      child.children.forEach((leaf) => {
        entries.push({
          id: leaf.id,
          l1: entry.label,
          l2: child.label,
          l3: leaf.label,
          l1Id: entry.id,
          l2Id: child.id,
          l3Id: leaf.id,
          pathNormalized: normalizeForTaxonomySearch(`${entry.label} ${child.label} ${leaf.label}`),
          idNormalized: normalizeForTaxonomySearch(leaf.id),
        });
      });
    });
  });
  return entries;
};

export const filterTaxonomySearchEntries = (
  entries: TaxonomySearchEntry[],
  query: string,
): TaxonomySearchEntry[] => {
  const pattern = taxonomyPattern(query);
  if (!pattern) return [];
  return entries.filter((entry) => pattern.test(entry.idNormalized) || pattern.test(entry.pathNormalized));
};

/** Keep each match and its ancestors once, in the same order as the full tree. */
export function groupTaxonomyResults(
  entries: readonly TaxonomyLevel1[],
  matches: readonly TaxonomySearchEntry[],
): TaxonomyLevel1[] {
  const visible = new Set<string>();
  for (const match of matches) {
    visible.add(match.l1Id);
    if (match.l2Id) visible.add(match.l2Id);
    if (match.l3Id) visible.add(match.l3Id);
  }
  const shown = ({ id }: { id: string }) => visible.has(id);
  return entries.filter(shown).map((entry) => {
    const children = entry.children.filter(shown).map((group) => ({
      ...group,
      children: group.children.filter(shown),
    }));
    return { ...entry, children };
  });
}
