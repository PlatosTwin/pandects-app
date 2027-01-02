import { localDateStamp } from "@/lib/local-date";
import { isTaxonomyType, type TaxonomyLevel1 } from "@/lib/taxonomy-search";

const BRANCH = "├── ";
const LAST_BRANCH = "└── ";
const TRUNK = "│   ";
const GAP = "    ";

/** "1 type", "2 types". */
export const countOf = (count: number, one: string, many = `${one}s`) =>
  `${count} ${count === 1 ? one : many}`;

const line = (prefix: string, label: string, id: string, counts?: string) =>
  `${prefix}${label} [${id}]${counts ? ` (${counts})` : ""}`;

/**
 * Renders the taxonomy as an indented box-drawing tree — the same
 * L1 > L2 > L3 shape the tree view draws, in a form that survives a paste
 * into a plain text field. Counts mirror the labels shown on screen.
 */
export const formatTaxonomyTreeText = (entries: TaxonomyLevel1[]): string => {
  const lines: string[] = [];

  entries.forEach((entry) => {
    lines.push(
      line(
        "",
        entry.label,
        entry.id,
        `${countOf(entry.groupCount, "group")}, ${countOf(entry.typeCount, "type")}`,
      ),
    );

    entry.children.forEach((child, childIndex) => {
      const isLastChild = childIndex === entry.children.length - 1;
      lines.push(
        line(
          isLastChild ? LAST_BRANCH : BRANCH,
          child.label,
          child.id,
          isTaxonomyType(child) ? undefined : countOf(child.children.length, "type"),
        ),
      );

      const leafTrunk = isLastChild ? GAP : TRUNK;
      child.children.forEach((leaf, leafIndex) => {
        const isLastLeaf = leafIndex === child.children.length - 1;
        lines.push(
          line(
            `${leafTrunk}${isLastLeaf ? LAST_BRANCH : BRANCH}`,
            leaf.label,
            leaf.id,
          ),
        );
      });
    });
  });

  return lines.join("\n");
};

/** e.g. `taxonomy_2026-08-06.txt`, stamped with the viewer's local date. */
export const taxonomyTextFileName = (
  kind: "main" | "tax",
  today?: Date,
  timeZone?: string,
) => {
  const base = kind === "tax" ? "tax_clause_taxonomy" : "taxonomy";
  return `${base}_${localDateStamp(today, timeZone)}.txt`;
};
