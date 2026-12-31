import { ShareButton } from "@/components/ShareButton";
import type { SearchSnapshot } from "@/hooks/use-search";
import { buildSearchStateParams } from "@/lib/url-params";
import type { SearchMode } from "@shared/search";
import { useActiveChips } from "./SearchActiveFilters";
import { hasAnySearchFilter, MODE_NOUNS } from "./search-ui";

interface ShareSearchProps {
  mode: SearchMode;
  disabled: boolean;
  committed: SearchSnapshot;
  clauseLabels: Record<string, string>;
  industryLabels: Record<string, string>;
}

export function ShareSearch({ mode, disabled, committed, clauseLabels, industryLabels }: ShareSearchProps) {
  // The address bar can contain an unsent draft. Share only the applied query.
  const { filters, sortBy, sortDirection } = committed;
  const params = buildSearchStateParams({ mode, filters, sortBy, sortDirection });
  if (mode !== "transactions" && !hasAnySearchFilter(filters, mode)) {
    params.set("page", String(filters.page ?? 1));
  }
  const chips = useActiveChips(filters, mode, clauseLabels, industryLabels);
  const detail = chips.map(({ label, value }) => `${label}: ${value}`);
  detail.push(`Sort: ${sortBy ?? "year"} ${sortDirection === "asc" ? "↑" : "↓"}`);
  if ((filters.page ?? 1) > 1) detail.push(`Page ${filters.page}`);
  return (
    <ShareButton key={String(disabled)} disabled={disabled} kind="search" path={`/search?${params}`} title={MODE_NOUNS[mode].title}
      detail={detail.join(" · ")} className="h-11 w-10 p-0 text-primary md:size-8 lg:w-auto lg:px-2" />
  );
}
