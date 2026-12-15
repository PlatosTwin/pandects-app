// @vitest-environment jsdom
import { createElement, type ComponentProps } from "react";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { ClauseTypeTree } from "@/lib/clause-types";
import { leafIdsOf, NestedCheckboxFilter, NestedCheckboxTree } from "./NestedCheckboxFilter";

const TREE: ClauseTypeTree = {
  Termination: {
    id: "term",
    children: {
      "Outside date": { id: "t-outside" },
      Breach: "t-breach",
    },
  },
  Deal: {
    "Purchase price": { id: "d-price" },
    Financing: {
      id: "d-fin",
      children: { "Debt financing": { id: "d-debt" } },
    },
  },
  Misc: "m-misc",
};

const LABELS: Record<string, string> = {
  "t-outside": "Outside date",
  "t-breach": "Breach",
  "d-price": "Purchase price",
  "d-debt": "Debt financing",
  "m-misc": "Misc",
};

type TreeProps = ComponentProps<typeof NestedCheckboxTree>;

function renderTree(overrides: Partial<TreeProps> = {}) {
  const props: TreeProps = {
    data: TREE,
    selectedValues: [],
    onToggle: vi.fn(),
    labelById: LABELS,
    noun: "clause types",
    onClear: vi.fn(),
    ...overrides,
  };
  render(createElement(NestedCheckboxTree, props));
  return props;
}

function categoryCheckbox(name: string) {
  const label = screen.getByText(name).closest("label");
  return within(label!).getByRole("checkbox") as HTMLInputElement;
}

afterEach(cleanup);

describe("leafIdsOf", () => {
  it("collects leaf ids at any depth, and a leaf is its own id", () => {
    expect(leafIdsOf(TREE.Termination).sort()).toEqual(["t-breach", "t-outside"]);
    expect(leafIdsOf(TREE.Deal).sort()).toEqual(["d-debt", "d-price"]);
    expect(leafIdsOf("m-misc")).toEqual(["m-misc"]);
  });
});

describe("NestedCheckboxTree", () => {
  it("lists top-level entries sorted and expands a category on demand", () => {
    renderTree();
    expect(screen.queryByText("Outside date")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Expand Termination" }));
    expect(screen.getByRole("button", { name: "Collapse Termination" }).getAttribute("aria-expanded")).toBe(
      "true",
    );
    expect(screen.getByText("Outside date")).toBeTruthy();
    expect(screen.getByText("Breach")).toBeTruthy();
  });

  it("selects every unselected leaf of a category, or clears it when all are selected", () => {
    const none = renderTree();
    fireEvent.click(categoryCheckbox("Termination"));
    expect(vi.mocked(none.onToggle).mock.calls.flat().sort()).toEqual(["t-breach", "t-outside"]);
    cleanup();

    const some = renderTree({ selectedValues: ["t-breach"] });
    expect(categoryCheckbox("Termination").indeterminate).toBe(true);
    fireEvent.click(categoryCheckbox("Termination"));
    expect(vi.mocked(some.onToggle).mock.calls).toEqual([["t-outside"]]);
    cleanup();

    const all = renderTree({ selectedValues: ["t-breach", "t-outside"] });
    expect(categoryCheckbox("Termination").checked).toBe(true);
    fireEvent.click(categoryCheckbox("Termination"));
    expect(vi.mocked(all.onToggle).mock.calls.flat().sort()).toEqual(["t-breach", "t-outside"]);
  });

  it("searches leaf names and parent paths, with keyboard selection", () => {
    const props = renderTree();
    const search = screen.getByLabelText("Search clause types");
    fireEvent.change(search, { target: { value: "financ" } });
    const list = screen.getByRole("list", { name: "Matching clause types" });
    expect(within(list).getAllByRole("button").map((b) => b.textContent)).toEqual([
      "Debt financingDeal › Financing",
    ]);

    fireEvent.change(search, { target: { value: "termination" } });
    expect(within(screen.getByRole("list")).getAllByRole("button")).toHaveLength(2);
    fireEvent.keyDown(search, { key: "ArrowDown" });
    fireEvent.keyDown(search, { key: "Enter" });
    // Matches keep the tree's order: Outside date, then Breach.
    expect(props.onToggle).toHaveBeenLastCalledWith("t-breach");

    fireEvent.keyDown(search, { key: "Escape" });
    expect((search as HTMLInputElement).value).toBe("");
  });

  it("says when nothing matches", () => {
    renderTree();
    fireEvent.change(screen.getByLabelText("Search clause types"), { target: { value: "zzz" } });
    expect(screen.getByText("No clause types match “zzz”.")).toBeTruthy();
  });

  it("shows the selection as removable chips with a Clear button", () => {
    const props = renderTree({ selectedValues: ["d-price", "unknown-id"] });
    expect(screen.getByText("Selected (2)")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Remove Purchase price" }));
    expect(props.onToggle).toHaveBeenCalledWith("d-price");
    expect(screen.getByRole("button", { name: "Remove Unknown clause type" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Clear" }));
    expect(props.onClear).toHaveBeenCalledTimes(1);
  });
});

describe("NestedCheckboxFilter trigger", () => {
  function trigger(selectedValues: string[], isLoading = false) {
    render(
      createElement(NestedCheckboxFilter, {
        label: "Clause type",
        placeholder: "All clause types",
        data: TREE,
        selectedValues,
        onToggle: vi.fn(),
        labelById: LABELS,
        noun: "clause types",
        isLoading,
      }),
    );
    const button = screen.getByRole("button", { name: /^Clause type:/ });
    const text = { label: button.getAttribute("aria-label"), text: button.textContent };
    cleanup();
    return text;
  }

  it("summarizes the selection", () => {
    expect(trigger([])).toEqual({
      label: "Clause type: All clause types",
      text: "All clause types",
    });
    expect(trigger([], true).text).toBe("Loading…");
    expect(trigger(["d-price"]).text).toBe("Purchase price");
    expect(trigger(["d-price", "m-misc", "t-breach"]).text).toBe("Purchase price +2");
  });
});
