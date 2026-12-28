export interface SearchCount {
  total_count: number;
  total_count_is_approximate?: boolean;
  count_metadata?: { method?: string };
  has_next: boolean;
}

/** A page floor or a full-text candidate ceiling cannot tell us how many matches there are. */
export function displayableTotal(page: SearchCount, seen: number): number | null {
  const method = page.count_metadata?.method;
  if (method === "filtered_lower_bound" || method === "fulltext_candidate_count") return null;
  if (page.total_count < seen + Number(page.has_next)) return null;
  return page.total_count;
}
