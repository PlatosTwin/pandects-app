// @vitest-environment jsdom
/**
 * Locks the rendered markup of the taxonomy page: search results (order,
 * level badges and match highlighting), the tree view and the tile view.
 */
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import type { ClauseTypeTree } from "@/lib/clause-types";

const useTaxonomyMock = vi.fn();
const useTaxonomyCountsMock = vi.fn();
vi.mock("@/hooks/use-taxonomy", () => ({
  useTaxonomy: (...args: unknown[]) => useTaxonomyMock(...args),
  useTaxonomyCounts: (...args: unknown[]) => useTaxonomyCountsMock(...args),
  useTaxonomyNodeExample: () => ({ example: null, isLoading: false, error: null }),
}));

import Taxonomy from "./Taxonomy";

const tree: ClauseTypeTree = {
  "Capital & Debt": {
    id: "L1-CAP",
    children: {
      "Capital Structure (Authorized)": {
        id: "L2-CAP-STR",
        children: {
          "Authorized Capital": { id: "L3-AUTH-CAP" },
          "Capitalization; Cap Table": { id: "L3-CAP-TABLE" },
        },
      },
      Indebtedness: {
        id: "L2-DEBT",
        children: { "No Debt": { id: "L3-NO-DEBT" } },
      },
    },
  },
  "Apex Matters": {
    id: "L1-APEX",
    children: {
      "Capex Limits": {
        id: "L2-CAPEX",
        children: { "Annual CAP-EX": { id: "L3-CAPEX-ANNUAL" } },
      },
    },
  },
};

/** One tag per line keeps the snapshot small and its diffs readable. */
function markupLines(container: HTMLElement): string {
  return container.innerHTML.replace(/></g, ">\n<");
}

beforeAll(() => {
  window.matchMedia = ((query: string) => ({
    matches: false,
    media: query,
    onchange: null,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    addListener: () => undefined,
    removeListener: () => undefined,
    dispatchEvent: () => false,
  })) as unknown as typeof window.matchMedia;
});

afterEach(() => {
  cleanup();
  useTaxonomyMock.mockReset();
  useTaxonomyCountsMock.mockReset();
});

function renderPage() {
  useTaxonomyMock.mockReturnValue({
    taxonomyTree: tree,
    isLoading: false,
    error: null,
    rawError: null,
    retry: vi.fn(),
  });
  useTaxonomyCountsMock.mockReturnValue({
    counts: { "L1-CAP": 12000, "L2-CAP-STR": 1500, "L3-AUTH-CAP": 1234, "L3-CAPEX-ANNUAL": 1 },
    isLoading: false,
    error: null,
  });
  return render(
    <MemoryRouter initialEntries={["/taxonomy"]}>
      <Taxonomy />
    </MemoryRouter>,
  );
}

describe("Taxonomy markup", () => {
  it("renders the same search results, tree view and tile view", () => {
    const { container } = renderPage();
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "c-a-p" } });
    expect(markupLines(container)).toMatchSnapshot("search results and tree view");

    fireEvent.change(screen.getByRole("textbox"), { target: { value: "debt" } });
    expect(markupLines(container)).toMatchSnapshot("single-result search");

    fireEvent.click(screen.getByRole("radio", { name: "Tile" }));
    expect(markupLines(container)).toMatchSnapshot("tile view");
  });
});
