// @vitest-environment jsdom
import type { ReactNode } from "react";
import { onlineManager, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, renderHook, waitFor } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, expect, it, onTestFinished, vi } from "vitest";
import { SearchPagination } from "@/components/search/SearchPagination";
import { authFetch } from "@/lib/auth-fetch";
import { SearchActiveFilters, useActiveChips } from "./SearchActiveFilters";
import { loadRecentSearches, saveRecentSearch } from "./search-ui";
import { useSearchState } from "./use-search-state";

const session = vi.hoisted(() => ({ owner: null as string | null | undefined, unavailable: false }));
vi.mock("@/hooks/use-auth", () => ({ useAuth: () => ({
  status: session.unavailable ? "unavailable" : session.owner === undefined ? "loading" : session.owner === null ? "anonymous" : "authenticated",
  user: session.owner ? { id: session.owner } : null,
}) }));
vi.mock("@/lib/auth-fetch", () => ({ authFetch: vi.fn() }));
vi.mock("@/lib/analytics", () => ({ trackEvent: vi.fn() }));
vi.mock("@/hooks/use-taxonomy", () => ({ useTaxonomy: () => ({ isLoading: false }) }));

afterEach(() => {
  cleanup();
  session.owner = null;
  session.unavailable = false;
  localStorage.clear();
  sessionStorage.clear();
  vi.clearAllMocks();
});

function searchWrapper(url: string, tier: "user" | "anonymous" = "user") {
  const client = new QueryClient();
  vi.mocked(authFetch).mockImplementation(async (input) => {
    const params = new URL(String(input), "http://localhost").searchParams;
    const page = Number(params.get("page"));
    const pageSize = Math.min(Number(params.get("page_size")), tier === "anonymous" ? 10 : 100);
    const first = (page - 1) * pageSize + 1;
    return Response.json({
      results: first > 80 ? [] : [{ id: "s", agreement_uuid: String(first) }],
      page,
      page_size: pageSize,
      access: { tier },
      total_count: 80,
      total_pages: Math.ceil(80 / pageSize),
      has_next: page * pageSize < 80,
      has_prev: page > 1,
    });
  });
  return function SearchWrapper({ children }: { children: ReactNode }) {
    return (
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={[url]}>{children}</MemoryRouter>
      </QueryClientProvider>
    );
  };
}

function mountSearch(url: string, tier: "user" | "anonymous" = "user") {
  return renderHook(() => ({ ...useSearchState({}, false), url: useLocation().search }), {
    wrapper: searchWrapper(url, tier),
  });
}

function renderSearch(url: string, tier: "user" | "anonymous" = "user") {
  return mountSearch(url, tier).result;
}

it("keeps keyboard focus when removing one or all filters changes the URL", async () => {
  function Filters() {
    const { filters, mode, clauseTypeLabelById, patchFilters, clearAll } = useSearchState({}, false);
    const chips = useActiveChips(filters, mode, clauseTypeLabelById);
    const location = useLocation();
    return (
      <section id="search-results" tabIndex={-1} aria-label="Results">
        <output>{location.search}</output>
        <SearchActiveFilters chips={chips} onRemove={patchFilters} onClearAll={clearAll} />
      </section>
    );
  }
  const view = render(<Filters />, { wrapper: searchWrapper("/search?year=2024&target=Acme") });
  const year = view.getByRole("button", { name: "Remove Year filter: 2024" });
  year.focus();
  fireEvent.click(year);
  await view.findByText("?target=Acme");
  const target = view.getByRole("button", { name: "Remove Target filter: Acme" });
  await waitFor(() => expect(document.activeElement).toBe(target));

  const clear = view.getByRole("button", { name: "Clear all" });
  clear.focus();
  fireEvent.click(clear);
  const results = view.getByRole("region", { name: "Results" });
  await waitFor(() => expect(document.activeElement).toBe(results));
});

it("hides recent searches until sign-in resolves and switches histories without replaying the URL", async () => {
  session.owner = undefined;
  localStorage.setItem("pandects.recentSearches.v2", "legacy");
  const entry = { search: "q=acquisition", label: "Acquisition", mode: "sections" } as const;
  saveRecentSearch(null, entry);
  saveRecentSearch("second", entry);
  const { result, rerender } = mountSearch("/search?q=merger");
  await waitFor(() => expect(result.current.active.results).toHaveLength(1));
  expect(result.current.recentSearches).toEqual([]);
  expect(localStorage.getItem("pandects.recentSearches.v2")).toBeNull();
  expect(loadRecentSearches(null)).toEqual([entry]);
  session.owner = "first";
  rerender();
  act(() => result.current.onKeywordSubmit("private", "phrase"));
  expect(result.current.recentSearches[0]?.search).toBe("q=private");
  session.owner = "second";
  rerender();
  expect(result.current.url).toBe("?q=private");
  expect(result.current.recentSearches).toEqual([entry]);
  act(() => result.current.onKeywordSubmit("other", "phrase"));
  expect(result.current.recentSearches.map(item => item.search)).toEqual(["q=other", entry.search]);
  session.owner = null;
  rerender();
  expect(result.current.recentSearches).toEqual([entry]);
  session.owner = "first";
  rerender();
  expect(result.current.recentSearches.map(item => item.search)).toEqual(["q=private"]);
});

it("does not put a signed-in query into guest history when a session check fails", async () => {
  session.unavailable = true;
  const result = renderSearch("/search");
  act(() => result.current.onKeywordSubmit("private", "phrase"));
  await waitFor(() => expect(result.current.active.results).toHaveLength(1));
  expect(result.current.recentSearches).toEqual([]);
  expect(loadRecentSearches(null)).toEqual([]);
});

it("keeps each keyword in recent searches but merges quick filter changes to one of them", async () => {
  const result = renderSearch("/search");
  const recent = () => result.current.recentSearches.map((item) => item.search);
  act(() => result.current.onKeywordSubmit("earnout", "phrase"));
  act(() => result.current.onKeywordSubmit("termination fee", "phrase"));
  expect(recent()).toEqual(["q=termination+fee", "q=earnout"]);
  act(() => result.current.patchFilters({ year: ["2024"] }));
  await waitFor(() => expect(recent()).toEqual(["year=2024&q=termination+fee", "q=earnout"]));
  act(() => result.current.patchFilters({ year: ["2023"] }));
  await waitFor(() => expect(recent()).toEqual(["year=2023&q=termination+fee", "q=earnout"]));
  act(() => result.current.onKeywordSubmit("termination fee", "all_terms"));
  expect(recent()).toHaveLength(2);
});

it("keeps a keyword search when the user moves to Tax, which has no keywords", async () => {
  const result = renderSearch("/search");
  act(() => result.current.onKeywordSubmit("earnout", "phrase"));
  act(() => result.current.onModeChange("tax"));
  act(() => result.current.patchFilters({ year: ["2024"] }));
  await waitFor(() => expect(result.current.recentSearches.map((item) => item.search))
    .toEqual(["year=2024&mode=tax", "q=earnout"]));
});

it("runs a pending filter change without copying it to another account's history", async () => {
  session.owner = "first";
  const { result, rerender } = mountSearch("/search");
  act(() => result.current.patchFilters({ target: ["Acme"] }));
  session.owner = "second";
  rerender();
  await waitFor(() => expect(result.current.active.results).toHaveLength(1));
  expect(result.current.url).toBe("?target=Acme");
  expect(result.current.recentSearches).toEqual([]);
  expect(loadRecentSearches("second")).toEqual([]);
});

it.each(["second", null])("keeps an inactive keyword out of Tax history after switching to %s", async (owner) => {
  session.owner = "first";
  const { result, rerender } = mountSearch("/search");
  act(() => result.current.onKeywordSubmit("private phrase", "all_terms"));
  await waitFor(() => expect(result.current.active.results).toHaveLength(1));
  act(() => result.current.onModeChange("tax"));
  session.owner = owner;
  rerender();
  act(() => result.current.patchFilters({ year: ["2024"] }));
  await waitFor(() => expect(loadRecentSearches(owner)).toHaveLength(1));
  expect(loadRecentSearches(owner)[0]?.search).toBe("year=2024&mode=tax");
});

it("keeps every clause change in a single picker action", () => {
  const state = renderSearch("/search");
  act(() => {
    state.current.onToggleFilterValue("clauseType", "parent");
    state.current.onToggleFilterValue("clauseType", "parent");
    state.current.onToggleFilterValue("clauseType", "child1");
    state.current.onToggleFilterValue("clauseType", "child2");
  });
  expect(state.current.filters.clauseType).toEqual(["child1", "child2"]);
});

it("keeps an anonymous Deals page in the same place after signing in", async () => {
  const guest = renderSearch("/search?mode=transactions", "anonymous");
  await waitFor(() => expect(guest.current.active.pageSize).toBe(10));
  act(() => guest.current.goToPage(8));
  await waitFor(() => expect(guest.current.dealSearch.results[0]?.agreement_uuid).toBe("71"));
  expect(guest.current.url).toBe("?page=8&page_size=10&mode=transactions");
  const signedIn = renderSearch("/search" + guest.current.url);
  await waitFor(() => expect(signedIn.current.dealSearch.results[0]?.agreement_uuid).toBe("71"));
});

it.each([
  ["page=2", 3, "21"],
  ["page=3", 6, "51"],
  ["page=2&page_size=50", 6, "51"],
] as const)("opens %s on the guest page containing its first deal", async (params, page, first) => {
  const guest = renderSearch(`/search?year=2024&${params}&mode=transactions&sort_by=value`, "anonymous");
  await waitFor(() => expect(guest.current.dealSearch.results[0]?.agreement_uuid).toBe(first));
  expect(guest.current.url).toBe(`?year=2024&page=${page}&page_size=10&mode=transactions&sort_by=value`);
  expect(authFetch).toHaveBeenCalledTimes(2);
});

it("does not request a guest keyword page past the API limit", async () => {
  const guest = renderSearch("/search?page=42&mode=transactions&q=fee", "anonymous");
  await waitFor(() => expect(guest.current.active.pageSize).toBe(10));
  expect(guest.current.beyondGuestLimit).toBe(true);
  expect(guest.current.url).toBe("?page=42&mode=transactions&q=fee");
  expect(authFetch).toHaveBeenCalledOnce();
});

it.each(["sections", "tax"])("preserves a shared %s page for sign-in when the guest offset changes", async (mode) => {
  const url = `/search?mode=${mode}&year=2024&page=2&page_size=50`;
  const guest = renderSearch(url, "anonymous");
  await waitFor(() => expect(guest.current.active.pageSize).toBe(10));
  expect(guest.current.beyondGuestLimit).toBe(true);
  expect(authFetch).toHaveBeenCalledOnce();
  const link = guest.current.url;
  expect(new URLSearchParams(link).get("page_size")).toBe("50");
  const signedIn = renderSearch("/search" + link);
  await waitFor(() => expect(signedIn.current.active.results[0]?.agreement_uuid).toBe("51"));
  expect(signedIn.current.mode).toBe(mode);
  expect(signedIn.current.beyondGuestLimit).toBe(false);
});

it.each(["sections", "tax"])("keeps aligned guest %s links readable", async (mode) => {
  for (const [page, size, first] of [[1, 50, "1"], [2, 10, "11"]] as const) {
    const guest = renderSearch(`/search?mode=${mode}&year=2024&page=${page}&page_size=${size}`, "anonymous");
    await waitFor(() => expect(guest.current.active.results[0]?.agreement_uuid).toBe(first));
    expect(guest.current.beyondGuestLimit).toBe(false);
  }
});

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

it.each([false, true])("resumes a paused search after reconnecting (prior results: %s)", async (prior) => {
  const result = renderSearch(prior ? "/search?year=2024" : "/search");
  if (prior) await waitFor(() => expect(result.current.active.results).toHaveLength(1));
  vi.mocked(authFetch).mockClear();
  onTestFinished(() => onlineManager.setOnline(true));
  act(() => onlineManager.setOnline(false));
  act(() => result.current.onKeywordSubmit("termination fee", "phrase"));
  await waitFor(() => expect(result.current.active.isPaused).toBe(true));
  expect(result.current.active.isPlaceholderData).toBe(prior);
  expect(authFetch).not.toHaveBeenCalled();

  act(() => onlineManager.setOnline(true));
  await waitFor(() => expect(result.current.active.isPaused).toBe(false));
  await waitFor(() => expect(result.current.active.isPlaceholderData).toBe(false));
  expect(result.current.active.results).toHaveLength(1);
  expect(authFetch).toHaveBeenCalledOnce();
});

it("moves the view and focus to the result list on both page and page size changes", async () => {
  const results = document.createElement("section");
  results.id = "search-results";
  results.tabIndex = -1;
  const scroll = vi.fn();
  results.scrollIntoView = scroll;
  document.body.append(results);
  onTestFinished(() => results.remove());

  const result = renderSearch("/search?mode=transactions");
  await waitFor(() => expect(result.current.active.results).toHaveLength(1));
  expect(scroll).not.toHaveBeenCalled();
  act(() => result.current.goToPage(2));
  expect(scroll).toHaveBeenNthCalledWith(1, { block: "start" });
  // The pager is inert while a page loads, so focus on it would be lost.
  expect(document.activeElement).toBe(results);
  await waitFor(() => expect(result.current.active.currentPage).toBe(2));
  act(() => result.current.changePageSize(50));
  expect(scroll).toHaveBeenNthCalledWith(2, { block: "start" });
  await waitFor(() => expect(result.current.active.pageSize).toBe(50));
  expect(result.current.active.currentPage).toBe(1);
});

function Pager() {
  const { active, goToPage, changePageSize } = useSearchState({}, false);
  return (
    <>
      <input aria-label="Keyword" />
      <section id="search-results" tabIndex={-1} aria-label="Results">
        <div aria-busy={active.isSearching}><a href="/agreements/A">Row</a></div>
        <SearchPagination
          currentPage={active.currentPage}
          totalPages={active.totalPages}
          pageSize={active.pageSize}
          totalCount={active.totalCount}
          hasNext={active.hasNext}
          hasPrev={active.hasPrev}
          onPageChange={goToPage}
          onPageSizeChange={changePageSize}
          isLoading={active.isSearching}
        />
      </section>
    </>
  );
}

function renderPager() {
  Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
  onTestFinished(() => { Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView"); });
  return render(<Pager />, { wrapper: searchWrapper("/search?mode=transactions") });
}

it("leaves focus with the control that the user goes to after typing a page number", async () => {
  const view = renderPager();
  const jump = await view.findByLabelText("Jump to page number");
  const results = view.getByRole("region", { name: "Results" });
  const focusResults = vi.spyOn(results, "focus");
  jump.focus();
  fireEvent.change(jump, { target: { value: "3" } });
  view.getByLabelText("Keyword").focus();
  await waitFor(() => expect(view.getByRole("button", { name: "Page 3" }).getAttribute("aria-current")).toBe("page"));
  expect(focusResults).not.toHaveBeenCalled();
  expect(document.activeElement).toBe(view.getByLabelText("Keyword"));

  jump.focus();
  fireEvent.change(jump, { target: { value: "2" } });
  fireEvent.keyDown(jump, { key: "Enter" });
  expect(document.activeElement).toBe(results);
});

it("moves focus to the results when the user goes to a row after typing a page number", async () => {
  const view = renderPager();
  const jump = await view.findByLabelText("Jump to page number");
  const results = view.getByRole("region", { name: "Results" });
  const row = view.getByRole("link", { name: "Row" });
  // No new page: the row stays, and so does focus.
  jump.focus();
  row.focus();
  expect(document.activeElement).toBe(row);

  jump.focus();
  fireEvent.change(jump, { target: { value: "3" } });
  row.focus();
  expect(document.activeElement).toBe(results);
});

it("moves focus to the results when the page size menu closes on a slow search, but not after Escape", async () => {
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  onTestFinished(() => { vi.unstubAllGlobals(); });
  const view = renderPager();
  const size = await view.findByRole("combobox", { name: "Results per page" });
  size.focus();
  fireEvent.keyDown(size, { key: "ArrowDown" });
  fireEvent.keyDown(await view.findByRole("option", { name: "50" }), { key: "Escape" });
  await waitFor(() => expect(document.activeElement).toBe(size));

  let finish!: () => void;
  const load = vi.mocked(authFetch).getMockImplementation()!;
  vi.mocked(authFetch).mockImplementationOnce(async (...request) => {
    await new Promise<void>((resolve) => { finish = resolve; });
    return load(...request);
  });
  fireEvent.keyDown(size, { key: "ArrowDown" });
  fireEvent.click(await view.findByRole("option", { name: "50" }));
  await waitFor(() => expect(view.queryByRole("option")).toBeNull());
  const results = view.getByRole("region", { name: "Results" });
  await waitFor(() => expect(document.activeElement).toBe(results));
  finish();
  await waitFor(() => expect(size.textContent).toBe("50"));
  expect(document.activeElement).toBe(results);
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

it.each(["sections", "transactions", "tax"])("guards %s results from the first facet edit until the new page arrives", async (mode) => {
  const result = renderSearch(`/search?year=2024&mode=${mode}`);
  await waitFor(() => expect(result.current.active.results).toHaveLength(1));
  expect(result.current.resultsStale).toBe(false);
  act(() => result.current.patchFilters({ year: ["2023"] }));
  expect(result.current.resultsStale).toBe(true);
  expect(result.current.active.isSearching).toBe(false);
  act(() => result.current.patchFilters({ year: ["2024"] }));
  expect(result.current.resultsStale).toBe(false);
  expect(authFetch).toHaveBeenCalledOnce();

  let finish!: (response: Response) => void;
  vi.mocked(authFetch).mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
  act(() => result.current.onToggleFilterValue("deal_status", "pending"));
  expect(result.current.resultsStale).toBe(true);
  await waitFor(() => expect(result.current.active.isPlaceholderData).toBe(true));
  expect(result.current.resultsStale).toBe(true);
  finish(Response.json({
    results: [{ id: "new", agreement_uuid: "new" }], page: 1, page_size: 25, access: { tier: "user" },
    total_count: 1, total_pages: 1, has_next: false, has_prev: false,
  }));
  await waitFor(() => expect(result.current.resultsStale).toBe(false));
  expect(result.current.active.results[0]?.agreement_uuid).toBe("new");
  act(() => result.current.clearAll());
  expect(result.current.resultsStale).toBe(true);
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
  const result = renderSearch("/search?" + prefix + "mode=tax");
  await waitFor(() => expect(result.current.mode).toBe("tax"));
  expect(result.current.recentSearches).toEqual([]);
  act(() => result.current.patchFilters({ include_rep_warranty: true }));
  await waitFor(() => expect(result.current.recentSearches[0]?.search).toBe(query));
});

it("keeps a tax representation exclusion in the request, shared link and recent search until reset", async () => {
  const base = "standard_id=tax.nav.reps&mode=tax";
  const result = renderSearch("/search?standard_id=TAX.NAV.REPS&mode=tax&include_rep_warranty=true");
  await waitFor(() => expect(result.current.active.results).toHaveLength(1));
  act(() => result.current.patchFilters({ include_rep_warranty: false }));
  const excluded = base + "&include_rep_warranty=false";
  await waitFor(() => expect(result.current.recentSearches[0]?.search).toBe(excluded));
  expect(result.current.url).toBe("?" + excluded);
  const request = () => new URL(String(vi.mocked(authFetch).mock.calls.at(-1)?.[0]), "http://localhost").searchParams;
  expect(request().get("tax_standard_id")).toBe("tax.nav.reps");
  expect(request().get("include_rep_warranty")).toBe("false");
  act(() => result.current.patchFilters({ include_rep_warranty: undefined }));
  await waitFor(() => expect(result.current.recentSearches[0]?.search).toBe(base));
  expect(result.current.url).toBe("?" + base);
  expect(request().has("include_rep_warranty")).toBe(false);
});
