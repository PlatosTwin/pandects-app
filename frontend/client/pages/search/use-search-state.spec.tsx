// @vitest-environment jsdom
import type { ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, renderHook, waitFor } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { authFetch } from "@/lib/auth-fetch";
import { useSearchState } from "./use-search-state";

vi.mock("@/lib/auth-fetch", () => ({ authFetch: vi.fn() }));
vi.mock("@/lib/analytics", () => ({ trackEvent: vi.fn() }));
vi.mock("@/hooks/use-taxonomy", () => ({ useTaxonomy: () => ({ isLoading: false }) }));

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.clearAllMocks();
});

function renderSearch(url: string) {
  const client = new QueryClient();
  vi.mocked(authFetch).mockImplementation(async (input) => {
    const params = new URL(String(input), "http://localhost").searchParams;
    const page = Number(params.get("page"));
    return Response.json({
      results: [{ id: "s", agreement_uuid: "a" }],
      page,
      page_size: Number(params.get("page_size")),
      access: { tier: "anonymous" },
      total_count: 80,
      total_pages: 4,
      has_next: true,
      has_prev: page > 1,
    });
  });
  return renderHook(() => ({ ...useSearchState({}, false), url: useLocation().search }), {
    wrapper: ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={[url]}>{children}</MemoryRouter>
      </QueryClientProvider>
    ),
  }).result;
}

it.each(["sections", "tax"])("restores unfiltered %s results from a reader return link", async (mode) => {
  const result = renderSearch("/search?mode=" + mode);
  expect(result.current.active.hasSearched).toBe(false);
  act(() => result.current.onKeywordSubmit("", "phrase"));
  await waitFor(() => expect(result.current.active.results).toHaveLength(1));
  const origin = result.current.url;
  expect(new URLSearchParams(origin).get("page")).toBe("1");
  const restored = renderSearch("/search" + origin);
  await waitFor(() => expect(restored.current.active.results).toHaveLength(1));
});

it("normalizes invalid page values before submitting a shared search", async () => {
  const result = renderSearch("/search?year=2025&page=-5&page_size=10.5");
  await waitFor(() => expect(result.current.active.results).toHaveLength(1));
  expect(result.current.active.committed?.filters).toMatchObject({ page: 1, page_size: 25 });
  expect(result.current.url).toBe("?year=2025");
});

it("loads the first page when returning to Deals from another mode", async () => {
  const result = renderSearch("/search?page=2&mode=transactions");
  await waitFor(() => expect(result.current.active.currentPage).toBe(2));
  act(() => result.current.onModeChange("sections"));
  act(() => result.current.onModeChange("transactions"));
  expect(result.current.url).toBe("?mode=transactions");
  expect(result.current.active.committed?.filters.page).toBe(1);
  await waitFor(() => expect(result.current.active.currentPage).toBe(1));
});

it("drops an in-flight Sections request before it can change the Deals page", async () => {
  vi.mocked(authFetch).mockImplementationOnce(() => new Promise<Response>(() => {}));
  const result = renderSearch("/search?year=2024&page=3");
  await waitFor(() => expect(result.current.active.isSearching).toBe(true));
  const signal = vi.mocked(authFetch).mock.calls[0][1]?.signal;
  act(() => result.current.onModeChange("transactions"));
  expect(signal?.aborted).toBe(true);
  expect(result.current.url).toBe("?year=2024&mode=transactions");
  expect(result.current.sectionSearch.committed).toBeNull();
});

it("keeps a new filter on page one when the old page finishes during the debounce", async () => {
  let resolvePage!: (response: Response) => void;
  vi.mocked(authFetch).mockImplementationOnce(() => new Promise<Response>((resolve) => {
    resolvePage = resolve;
  }));
  const result = renderSearch("/search?year=2024&page=3");
  await waitFor(() => expect(result.current.active.isSearching).toBe(true));
  act(() => result.current.patchFilters({ year: ["2023"] }));
  resolvePage(Response.json({
    results: [{ id: "old" }], page: 3, page_size: 25, access: { tier: "user" },
    total_count: 80, total_pages: 4, has_next: true, has_prev: true,
  }));
  await waitFor(() => expect(result.current.active.committed?.filters.year).toEqual(["2023"]));
  expect(result.current.active.committed?.filters.page).toBe(1);
  expect(result.current.url).toBe("?year=2023");
});

it("uses the current sort and page size when returning to Deals", async () => {
  const result = renderSearch("/search?year=2024&mode=transactions");
  await waitFor(() => expect(result.current.active.results).toHaveLength(1));
  act(() => result.current.onModeChange("sections"));
  act(() => result.current.sortResults("acquirer", "asc"));
  act(() => result.current.changePageSize(50));
  act(() => result.current.onModeChange("transactions"));
  expect(result.current.active.committed).toMatchObject({
    sortBy: "acquirer", sortDirection: "asc", filters: { page_size: 50, page: 1 },
  });
  expect(result.current.url).toContain("sort_by=acquirer&sort_direction=asc");
});

it.each(["sortResults", "onTableSort"] as const)("starts Value largest first from %s and reverses from the header", async (sort) => {
  const result = renderSearch("/search?page=2&mode=transactions&sort_by=target&sort_direction=asc");
  await waitFor(() => expect(result.current.active.currentPage).toBe(2));
  act(() => result.current[sort]("value"));
  expect(result.current.url).toBe("?mode=transactions&sort_by=value");
  expect(result.current.active.committed).toMatchObject({
    sortBy: "value", sortDirection: "desc", filters: { page: 1 },
  });
  act(() => result.current.onTableSort("value"));
  expect(result.current.url).toBe("?mode=transactions&sort_by=value&sort_direction=asc");
  expect(result.current.active.committed?.sortDirection).toBe("asc");
});

it("keeps a shared Value sort through paging, filters and keyword searches", async () => {
  const result = renderSearch("/search?mode=transactions&sort_by=value&sort_direction=asc");
  await waitFor(() => expect(result.current.active.results).toHaveLength(1));
  act(() => result.current.goToPage(2));
  await waitFor(() => expect(result.current.active.currentPage).toBe(2));
  expect(result.current.url).toContain("page=2&mode=transactions&sort_by=value&sort_direction=asc");
  act(() => result.current.patchFilters({ year: ["2024"] }));
  await waitFor(() => expect(result.current.active.committed?.filters.year).toEqual(["2024"]));
  act(() => result.current.onKeywordSubmit("merger", "phrase"));
  await waitFor(() => {
    const request = vi.mocked(authFetch).mock.calls.at(-1)![0];
    const params = new URL(String(request), "http://localhost").searchParams;
    expect(Object.fromEntries(params)).toMatchObject({
      year: "2024", text_query: "merger", page: "1", sort_by: "value", sort_direction: "asc",
    });
  });
  expect(result.current.recentSearches[0]?.search).toContain("sort_by=value&sort_direction=asc");
});

it.each(["sections", "tax"] as const)("resets unsupported Value links and mode switches for %s", async (mode) => {
  const result = renderSearch(`/search?mode=${mode}&year=2024&sort_by=value&sort_direction=asc`);
  await waitFor(() => expect(result.current.active.results).toHaveLength(1));
  expect(result.current.active.committed).toMatchObject({ sortBy: "year", sortDirection: "desc" });
  act(() => result.current.onModeChange("transactions"));
  act(() => result.current.sortResults("value", "asc"));
  act(() => result.current.patchFilters({ year: ["2023"] }));
  act(() => result.current.onModeChange(mode));
  expect(result.current.url).not.toContain("sort_by=value");
  expect(result.current.active.committed).toMatchObject({
    sortBy: "year", sortDirection: "desc", filters: { year: ["2023"] },
  });
});

it.each(["", "year=2024&"])("keeps reps and warranties in the recent Tax search link with %s", async (prefix) => {
  const query = prefix + "mode=tax&include_rep_warranty=true";
  const result = renderSearch("/search?" + query);
  await waitFor(() => expect(result.current.recentSearches[0]?.search).toBe(query));
});
