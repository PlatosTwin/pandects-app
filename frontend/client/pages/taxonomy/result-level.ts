import type { TaxonomySearchEntry } from "@/lib/taxonomy-search";

export const getResultLevel = (result: TaxonomySearchEntry) =>
  result.l3 ? "L3" : result.l2 ? "L2" : "L1";

// Deeper matches use stronger fills in both themes.
export const getResultLevelStyles = (level: string) => {
  switch (level) {
    case "L3":
      return "border-transparent bg-primary text-primary-foreground";
    case "L2":
      return "border-transparent bg-primary/15 text-primary";
    default:
      return "border-primary/30 text-primary";
  }
};
