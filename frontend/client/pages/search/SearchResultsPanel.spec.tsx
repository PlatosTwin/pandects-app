// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { SearchResultsPanel } from "./SearchResultsPanel";
import { describeEmptyClauseTypeSearch } from "./search-ui";

afterEach(cleanup);

const LABELS = { "ma.governing_law": "Governing Law" };
const COVERAGE = "Labels cover part of the agreements, so a missing result does not mean that the clause is absent.";

function renderEmpty(selectedIds: string[], labels: Record<string, string> = LABELS) {
  render(
    <SearchResultsPanel
      mode="sections"
      hasSearched
      isSearching={false}
      isSlow={false}
      isFirstLoad={false}
      error={null}
      signInHref="/account"
      totalCount={0}
      totalCountIsApproximate={false}
      resultsLength={0}
      mobileFilters={null}
      sortControls={null}
      chips={null}
      onDownloadAll={vi.fn()}
      selectedSize={0}
      onDownloadSelected={vi.fn()}
      onClearSelection={vi.fn()}
      emptyState={null}
      noMatchesNote={describeEmptyClauseTypeSearch(selectedIds, labels)}
      results={null}
      pagination={null}
      skeleton={null}
    />,
  );
}

it("states what the labels cover when a clause-type search finds nothing", () => {
  renderEmpty(["ma.governing_law"]);
  expect(screen.getByText(COVERAGE, { exact: false })).toBeTruthy();
});

it("names the earlier taxonomy when the link holds an id that the tree does not", () => {
  renderEmpty(["5e59453aaa9255c4"]);
  expect(screen.getByText(/comes from an earlier taxonomy/)).toBeTruthy();
});

it("does not call an id old while the tree is not loaded", () => {
  renderEmpty(["5e59453aaa9255c4"], {});
  expect(screen.queryByText(/earlier taxonomy/)).toBeNull();
});

it("says nothing about labels without a clause-type filter", () => {
  renderEmpty([]);
  expect(screen.getByText("Remove a filter or try a different keyword.")).toBeTruthy();
});
