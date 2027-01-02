// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { buildLoginPathWithNext } from "@/lib/auth-next";
import { SearchResultsPanel, type SearchResultsPanelProps } from "./SearchResultsPanel";
import { describeClauseTypeCoverage, describeEmptyClauseTypeSearch } from "./search-ui";
import { SearchReturn } from "./search-return";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const LABELS = { "ma.governing_law": "Governing Law" };
const COVERAGE = "Labels cover part of the agreements, so a missing result does not mean that the clause is absent.";

function renderPanel(
  selectedIds: string[],
  labels: Record<string, string> = LABELS,
  unknownTotal = false,
  overrides: Partial<SearchResultsPanelProps> = {},
) {
  const panel = (more: Partial<SearchResultsPanelProps> = {}) => (
    <SearchResultsPanel
      mode="sections"
      hasSearched
      isSearching={false}
      isPaused={false}
      resultsStale={false}
      isSlow={false}
      isFirstLoad={false}
      error={null}
      signInHref="/login"
      totalCount={unknownTotal ? 51 : 0}
      totalCountIsApproximate={unknownTotal}
      totalUnavailable={unknownTotal}
      resultsLength={unknownTotal ? 25 : 0}
      currentPage={1}
      totalPages={1}
      mobileFilters={null}
      sortControls={null}
      chips={null}
      isAnonymous
      onDownloadAll={vi.fn()}
      selectedSize={0}
      onDownloadSelected={vi.fn()}
      onClearSelection={vi.fn()}
      emptyState={null}
      noMatchesNote={describeEmptyClauseTypeSearch(selectedIds, labels)}
      coverageNote={describeClauseTypeCoverage(selectedIds)}
      results={null}
      pagination={null}
      skeleton={null}
      {...overrides}
      {...more}
    />
  );
  // Only a panel with a clause type has a link of its own.
  const { rerender } = render(panel(), { wrapper: selectedIds.length > 0 ? MemoryRouter : undefined });
  return (more: Partial<SearchResultsPanelProps>) => rerender(panel(more));
}

it.each(["transactions", "sections", "tax"] as const)("offers sign-in instead of unrelated %s results past the guest limit", (mode) => {
  const path = `/search?mode=${mode}&page=2&page_size=50`;
  renderPanel([], LABELS, false, {
    mode, beyondGuestLimit: true, resultsLength: 10, results: "Wrong page", signInHref: buildLoginPathWithNext(path),
  });
  expect(screen.queryByText("Wrong page")).toBeNull();
  const signIn = screen.getByRole("link", { name: "Sign in" });
  expect(signIn.getAttribute("href")).toBe(`/login?next=${encodeURIComponent(path)}`);
});

it.each([[1, "1 agreement"], [2, "2 agreements"]] as const)("reports %i agreement rows in the Deals tab", (count, expected) => {
  renderPanel([], LABELS, false, { mode: "transactions", totalCount: count, resultsLength: count });
  expect(screen.getByText(expected)).toBeTruthy();
});

it("tells a screen reader which page of results is shown", () => {
  const status = (page: number, totalPages: number, overrides: Partial<SearchResultsPanelProps> = {}) => {
    renderPanel([], LABELS, false, { totalCount: 80, resultsLength: 25, currentPage: page, totalPages, ...overrides });
    const text = screen.getByRole("status").textContent;
    cleanup();
    return text;
  };
  expect(status(1, 4)).toBe("80 sections, page 1");
  expect(status(2, 4)).toBe("80 sections, page 2");
  expect(status(1, 1)).toBe("80 sections");
  // The rows still belong to the earlier page.
  expect(status(1, 4, { isSearching: true, isSlow: true, resultsStale: true })).toBe("Still searching…");
});

it("does not blame a keyword for a slow search", () => {
  renderPanel([], LABELS, false, { isSearching: true, isFirstLoad: true, isSlow: true });
  const notice = screen.getByText(/Broad .*searches can take up to 20 seconds/);
  expect(notice.textContent).not.toMatch(/keyword/i);
});

it("keeps full-result CSV export available on phones even with a row selected", async () => {
  const onDownloadAll = vi.fn();
  const onDownloadSelected = vi.fn();
  renderPanel([], LABELS, false, {
    totalCount: 73, resultsLength: 25, selectedSize: 1, onDownloadAll, onDownloadSelected,
  });
  const trigger = screen.getByRole("button", { name: "More result actions" });
  // jsdom does not apply Tailwind's responsive utilities.
  expect(trigger.closest(".hidden, .max-sm\\:hidden, .max-md\\:hidden")).toBeNull();
  fireEvent.keyDown(trigger, { key: "ArrowDown" });
  fireEvent.click(await screen.findByRole("menuitem", { name: "Download CSV (all results)" }));
  expect(onDownloadAll).toHaveBeenCalledOnce();
  expect(onDownloadSelected).not.toHaveBeenCalled();
});

it.each([
  [true, 200, false, "all results"],
  [true, 201, false, "up to 200 results"],
  [false, 2001, false, "up to 2,000 results"],
  [false, 51, true, "up to 2,000 results"],
] as const)("states the CSV limit before download (anonymous %s, total %i, unknown %s)", async (
  isAnonymous, totalCount, unknownTotal, scope,
) => {
  const onDownloadAll = vi.fn();
  renderPanel([], LABELS, unknownTotal, { isAnonymous, totalCount, resultsLength: 10, onDownloadAll });
  fireEvent.keyDown(screen.getByRole("button", { name: "More result actions" }), { key: "ArrowDown" });
  fireEvent.click(await screen.findByRole("menuitem", { name: `Download CSV (${scope})` }));
  expect(onDownloadAll).toHaveBeenCalledOnce();
});

it.each(["sections", "transactions", "tax"] as const)("guards %s rows and exports before the fetch starts", async (mode) => {
  const onDownloadAll = vi.fn();
  const onToggle = vi.fn();
  renderPanel([], LABELS, false, {
    mode, resultsStale: true, selectedSize: 2, resultsLength: 2, totalCount: 2,
    onCompare: vi.fn(), onDownloadAll,
    results: <a href="/agreements/A">Read agreement</a>,
    pagination: <button>Next page</button>,
    selectPage: { checked: true, onToggle, label: "Select page" },
  });
  expect(screen.getByText("Read agreement").closest("[inert]")).toBeTruthy();
  expect(screen.getByText("Next page").closest("[inert]")).toBeTruthy();
  expect(screen.queryByText("Searching…")).toBeNull();
  expect(screen.queryByRole("region", { name: "Selected results" })).toBeNull();
  fireEvent.click(screen.getByRole("checkbox", { name: "Select page" }));
  expect(onToggle).not.toHaveBeenCalled();
  fireEvent.keyDown(screen.getByRole("button", { name: "More result actions" }), { key: "ArrowDown" });
  const download = await screen.findByRole("menuitem", { name: "Download CSV (all results)" });
  expect(download.getAttribute("aria-disabled")).toBe("true");
  fireEvent.click(download);
  expect(onDownloadAll).not.toHaveBeenCalled();
});

it.each([true, false])("only guards stale rows during a fetch (stale %s)", (resultsStale) => {
  const onToggle = vi.fn();
  renderPanel([], LABELS, false, {
    isSearching: true,
    resultsStale,
    resultsLength: 1,
    totalCount: 1,
    results: <a href="/agreements/A">Read agreement</a>,
    selectPage: { checked: false, onToggle, label: "Select all sections on this page" },
  });
  fireEvent.click(screen.getByRole("checkbox", { name: "Select all sections on this page" }));
  expect(onToggle).toHaveBeenCalledTimes(resultsStale ? 0 : 1);
  expect(Boolean(screen.getByText("Read agreement").closest("[inert]"))).toBe(resultsStale);
});

it("restores the reader link on Back while cached rows refresh in the background", async () => {
  vi.stubGlobal("scrollBy", vi.fn());
  vi.spyOn(HTMLElement.prototype, "getClientRects").mockReturnValue([new DOMRect()] as unknown as DOMRectList);
  const search = "?mode=sections";
  const point = { key: "last", search, reader: "/agreements/A", index: 0, top: 200, expanded: new Set<string>() };
  renderPanel([], LABELS, false, {
    isSearching: true,
    resultsStale: false,
    resultsLength: 1,
    totalCount: 1,
    results: (
      <MemoryRouter initialEntries={[`/search${search}`]}>
        <SearchReturn returnPoint={point}>
          <a href={point.reader}>Read agreement</a>
        </SearchReturn>
      </MemoryRouter>
    ),
  });
  const link = screen.getByRole("link", { name: "Read agreement" });
  // jsdom allows focus on descendants of inert elements, unlike a browser.
  expect(link.closest("[inert]")).toBeNull();
  await waitFor(() => expect(document.activeElement).toBe(link));
});

it.each([0, 10])("waits for a connection instead of reporting results from %i old rows", (resultsLength) => {
  renderPanel([], LABELS, false, {
    isPaused: true,
    resultsStale: resultsLength > 0,
    resultsLength,
    totalCount: resultsLength,
    results: <a href="/agreements/A">Old agreement</a>,
    pagination: <button>Next page</button>,
  });
  expect(screen.getByRole("status").textContent).toBe("Waiting for a connection");
  expect(screen.getByText(/resume when you're back online/)).toBeTruthy();
  expect(screen.queryByText(/No sections match/)).toBeNull();
  expect(screen.queryByText("Old agreement")).toBeNull();
  expect(screen.queryByText("Next page")).toBeNull();
});

it("announces page size without claiming an unknown total", () => {
  renderPanel([], LABELS, true);
  expect(screen.getByRole("status").textContent).toBe("25 sections on this page");
});

it("states what the labels cover when a clause-type search finds nothing", () => {
  renderPanel(["ma.governing_law"]);
  expect(screen.getByText(COVERAGE, { exact: false })).toBeTruthy();
});

it("names the earlier taxonomy when the link holds an id that the tree does not", () => {
  renderPanel(["5e59453aaa9255c4"]);
  expect(screen.getByText(/comes from an earlier taxonomy/)).toBeTruthy();
});

it("does not call an id old while the tree is not loaded", () => {
  renderPanel(["5e59453aaa9255c4"], {});
  expect(screen.queryByText(/earlier taxonomy/)).toBeNull();
});

it("says nothing about labels without a clause-type filter", () => {
  renderPanel([]);
  expect(screen.getByText("Remove a filter or try a different keyword.")).toBeTruthy();
});

it.each(["sections", "transactions", "tax"] as const)(
  "says beside a %s count that a clause type misses unlabeled agreements",
  (mode) => {
    renderPanel(["ma.governing_law"], LABELS, false, { mode, totalCount: 116, resultsLength: 25 });
    const note = screen.getByText(/this count leaves out agreements that have the clause but no label/);
    expect(screen.getByRole("link", { name: /^Coverage and limitations/ }).getAttribute("href"))
      .toBe("/sources-methods#gaps-and-callouts");
    // A live region would read it again on every page.
    expect(note.closest("[role=status], [aria-live]")).toBeNull();
    expect(screen.queryByText(COVERAGE, { exact: false })).toBeNull();
  },
);

it("shows no count note without a clause type, and only one note with no rows", () => {
  renderPanel([], LABELS, false, { totalCount: 5, resultsLength: 5 });
  expect(screen.queryByText(/this count leaves out/)).toBeNull();
  cleanup();
  renderPanel(["ma.governing_law"]);
  expect(screen.getByText(COVERAGE, { exact: false })).toBeTruthy();
  expect(screen.queryByText(/this count leaves out/)).toBeNull();
});

it("offers the first page instead of claiming there are no matches on an empty later page", () => {
  const onFirstPage = vi.fn();
  renderPanel(["ma.governing_law"], LABELS, false, { totalCount: 17, onFirstPage });
  expect(screen.queryByText(/No sections match/)).toBeNull();
  expect(screen.getByText("17 sections")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Go to first page" }));
  expect(onFirstPage).toHaveBeenCalledOnce();
});

it.each([
  ["the same control", <button key="sort">Sort</button>, () => screen.getByText("Sort")],
  ["the panel when new rows replaced it", <a key="new" href="#new">New row</a>, () => document.getElementById("search-results")],
] as const)("returns focus after a load to %s", (_where, nextResults, target) => {
  const update = renderPanel([], LABELS, false, {
    totalCount: 1, resultsLength: 1, results: <button key="sort">Sort</button>,
  });
  screen.getByText("Sort").focus();
  update({ resultsStale: true });
  // A browser takes focus from an inert part when it paints. jsdom does not.
  (document.activeElement as HTMLElement).blur();
  update({ results: nextResults });
  expect(document.activeElement).toBe(target());
});

it("leaves focus alone after a load when the user moved on", () => {
  const update = renderPanel([], LABELS, false, {
    totalCount: 1, resultsLength: 1, results: <button>Sort</button>, sortControls: <button>Density</button>,
  });
  screen.getByText("Sort").focus();
  update({ resultsStale: true });
  screen.getByText("Density").focus();
  update({});
  expect(document.activeElement).toBe(screen.getByText("Density"));
});

it("moves focus to the results when Clear selection goes away", async () => {
  const update = renderPanel([], LABELS, false, { totalCount: 1, resultsLength: 1, selectedSize: 1 });
  screen.getByRole("button", { name: "Clear selection" }).focus();
  update({ selectedSize: 0 });
  await waitFor(() => expect(document.activeElement).toBe(document.getElementById("search-results")));
});

it("moves focus to the results when Try again goes away", async () => {
  const update = renderPanel([], LABELS, false, { error: new Error("offline"), onRetry: vi.fn() });
  screen.getByRole("button", { name: "Try again" }).focus();
  update({ error: null, isSearching: true });
  expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
  await waitFor(() => expect(document.activeElement?.id).toBe("search-results"));
});
