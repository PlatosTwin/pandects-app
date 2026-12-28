// @vitest-environment jsdom
/** ARIA/DOM contract for the results-header sort and density controls. */
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, onTestFinished, vi } from "vitest";

import { ResultsToolbar, type ResultsToolbarProps } from "./ResultsToolbar";

afterEach(cleanup);

function baseProps(overrides: Partial<ResultsToolbarProps> = {}): ResultsToolbarProps {
  return {
    sortBy: "year",
    sortDirection: "desc",
    onSortResults: vi.fn(),
    onToggleSortDirection: vi.fn(),
    mode: "sections",
    ...overrides,
  };
}

describe("ResultsToolbar", () => {
  it("exposes the sort select by name and names the direction a click switches to", () => {
    const props = baseProps({ sortDirection: "desc" });
    render(<ResultsToolbar {...props} />);

    expect(screen.getByRole("combobox", { name: "Sort sections by" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Sort ascending" }));
    expect(props.onToggleSortDirection).toHaveBeenCalledTimes(1);
  });

  it("labels the ascending state as switching to descending", () => {
    render(<ResultsToolbar {...baseProps({ sortDirection: "asc" })} />);
    expect(screen.getByRole("button", { name: "Sort descending" })).toBeTruthy();
  });

  it.each(["transactions", "sections", "tax"] as const)("offers Value only for deals in %s", (mode) => {
    if (!("scrollIntoView" in Element.prototype)) {
      Object.defineProperty(Element.prototype, "scrollIntoView", { value: vi.fn(), configurable: true });
      onTestFinished(() => { Reflect.deleteProperty(Element.prototype, "scrollIntoView"); });
    }
    const props = baseProps({ mode });
    render(<ResultsToolbar {...props} />);
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "ArrowDown" });
    const option = screen.queryByRole("option", { name: /Value/ });
    if (mode === "transactions") {
      expect(option).toBeTruthy();
      fireEvent.click(option!);
      expect(props.onSortResults).toHaveBeenCalledWith("value");
    } else {
      expect(option).toBeNull();
    }
  });

  it("reports density changes and ignores deselecting the active option", () => {
    const onDensityChange = vi.fn();
    render(<ResultsToolbar {...baseProps({ density: "comfy", onDensityChange })} />);

    fireEvent.click(screen.getByRole("radio", { name: "Compact density" }));
    expect(onDensityChange).toHaveBeenCalledWith("compact");

    onDensityChange.mockClear();
    fireEvent.click(screen.getByRole("radio", { name: "Comfy density" }));
    expect(onDensityChange).not.toHaveBeenCalled();
  });

  it("hides the density toggle when no handler is given", () => {
    render(<ResultsToolbar {...baseProps()} />);
    expect(screen.queryByRole("radio")).toBeNull();
  });
});
