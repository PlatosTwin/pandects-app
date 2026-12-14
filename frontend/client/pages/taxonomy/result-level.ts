import type { TaxonomySearchEntry } from "@/lib/taxonomy-search";

export const getResultLevel = (result: TaxonomySearchEntry) =>
  result.l3 ? "L3" : result.l2 ? "L2" : "L1";

// Depth encoded as darkness steps off the primary token: L3 is primary,
// L2 and L1 mix progressively more black into it.
export const getResultLevelStyles = (level: string) => {
  switch (level) {
    case "L3":
      return "border-transparent bg-primary text-white";
    case "L2":
      return "border-transparent bg-[color-mix(in_srgb,hsl(var(--primary))_72%,black)] text-white";
    default:
      return "border-transparent bg-[color-mix(in_srgb,hsl(var(--primary))_45%,black)] text-white";
  }
};
