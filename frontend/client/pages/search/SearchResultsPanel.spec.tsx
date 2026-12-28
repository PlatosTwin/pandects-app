// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { SearchResultsPanel } from "./SearchResultsPanel";
import { describeEmptyClauseTypeSearch } from "./search-ui";

afterEach(cleanup);

const LABELS = { "ma.governing_law": "Governing Law" };
const COVERAGE = "Labels cover part of the agreements, so a missing result does not mean that the clause is absent.";

function renderPanel(selectedIds: string[], labels: Record<string, string> = LABELS, unknownTotal = false) {
  render(
    <SearchResultsPanel
      mode="sections"
      hasSearched
      isSearching={false}
      isSlow={false}
      isFirstLoad={false}
      error={null}
      signInHref="/account"
      totalCount={unknownTotal ? 51 : 0}
      totalCountIsApproximate={unknownTotal}
      totalUnavailable={unknownTotal}
      resultsLength={unknownTotal ? 25 : 0}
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
