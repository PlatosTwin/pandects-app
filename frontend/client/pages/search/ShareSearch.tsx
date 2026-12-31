import { CopyLinkButton } from "@/components/CopyLinkButton";
import type { SearchSnapshot } from "@/hooks/use-search";
import { buildSearchStateParams } from "@/lib/url-params";
import type { SearchMode } from "@shared/search";
import { hasAnySearchFilter } from "./search-ui";

interface ShareSearchProps {
  mode: SearchMode;
  disabled: boolean;
  committed: SearchSnapshot;
}

export function ShareSearch({ mode, disabled, committed }: ShareSearchProps) {
  // The address bar can contain an unsent draft. Copy only the applied query.
  function searchPath() {
    const { filters, sortBy, sortDirection } = committed;
    const params = buildSearchStateParams({ mode, filters, sortBy, sortDirection });
    if (mode !== "transactions" && !hasAnySearchFilter(filters, mode)) {
      params.set("page", String(filters.page ?? 1));
    }
    return `/search?${params}`;
  }

  return (
    <CopyLinkButton
      label="Copy search link"
      variant="outline"
      disabled={disabled}
      path={searchPath}
      className="h-11 w-10 p-0 text-primary md:size-8 lg:w-auto lg:px-2"
    />
  );
}
