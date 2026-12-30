// @vitest-environment jsdom
import { createElement, type ComponentProps } from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, onTestFinished, vi } from "vitest";

import { SearchPagination } from "./SearchPagination";

type Props = ComponentProps<typeof SearchPagination>;

function renderPagination(overrides: Partial<Props> = {}) {
  const props: Props = {
    currentPage: 5,
    totalPages: 20,
    pageSize: 10,
    totalCount: 195,
    hasNext: true,
    hasPrev: true,
    onPageChange: vi.fn(),
    onPageSizeChange: vi.fn(),
    ...overrides,
  };
  const view = render(createElement(MemoryRouter, null, createElement(SearchPagination, props)));
  return {
    props,
    rerender: (next: Partial<Props>) =>
      view.rerender(
        createElement(MemoryRouter, null, createElement(SearchPagination, { ...props, ...next })),
      ),
  };
}

function pageButtons(): string[] {
  return screen
    .getAllByRole("button", { name: /^Page \d+$/ })
    .map((button) => button.textContent ?? "");
}

function jumpInput() {
  return screen.getByLabelText("Jump to page number") as HTMLInputElement;
}

afterEach(cleanup);

describe("SearchPagination", () => {
  it("keeps Next and the actual range when the count is a lower bound", () => {
    renderPagination({ currentPage: 2, pageSize: 25, rowCount: 25, totalCount: 51,
      totalCountIsApproximate: true, totalUnavailable: true });
    expect(screen.getByText("26–50")).toBeTruthy();
    expect(screen.queryByText(/of about/)).toBeNull();
    expect(screen.queryByRole("button", { name: /^Page \d+$/ })).toBeNull();
    expect(screen.getAllByRole("button", { name: "Next page" }).every(b => !b.hasAttribute("disabled"))).toBe(true);
  });

  it("renders nothing without results", () => {
    renderPagination({ totalCount: 0 });
    expect(screen.queryByRole("navigation")).toBeNull();
  });

  it("shows the result range and two pages each side of the current one", () => {
    renderPagination();
    expect(screen.getByText(/41–50 of/).textContent).toBe("41–50 of 195");
    expect(pageButtons()).toEqual(["1", "3", "4", "5", "6", "7", "20"]);
    expect(screen.getByRole("button", { name: "Page 5" }).getAttribute("aria-current")).toBe(
      "page",
    );
  });

  it("clamps the last range to the total and drops ellipses near the ends", () => {
    renderPagination({ currentPage: 20, hasNext: false, totalCount: 195 });
    expect(screen.getByText(/191–195 of/)).toBeTruthy();
    expect(pageButtons()).toEqual(["1", "18", "19", "20"]);
    for (const next of screen.getAllByRole("button", { name: "Next page" })) {
      expect((next as HTMLButtonElement).disabled).toBe(true);
    }
  });

  it("caps pages at maxPage", () => {
    const { props } = renderPagination({ currentPage: 100, totalPages: 400, maxPage: 100 });
    expect(pageButtons().at(-1)).toBe("100");
    for (const next of screen.getAllByRole("button", { name: "Next page" })) {
      expect((next as HTMLButtonElement).disabled).toBe(true);
    }
    fireEvent.change(jumpInput(), { target: { value: "250" } });
    fireEvent.keyDown(jumpInput(), { key: "Enter" });
    expect(props.onPageChange).not.toHaveBeenCalled();
    expect(jumpInput().value).toBe("100");
  });

  it("jumps to a typed page, clamped to the range, and resets bad input", () => {
    const { props } = renderPagination();
    fireEvent.change(jumpInput(), { target: { value: "99" } });
    fireEvent.keyDown(jumpInput(), { key: "Enter" });
    expect(props.onPageChange).toHaveBeenLastCalledWith(20, false);

    fireEvent.change(jumpInput(), { target: { value: "" } });
    fireEvent.blur(jumpInput());
    expect(jumpInput().value).toBe("5");
  });

  it.each([
    ["Tab", 3, "6", "Previous page", "Previous page"],
    ["Tab", 3, "1", "Previous page", "Page 1"],
    ["Shift+Tab", 3, "6", "Results per page", "Results per page"],
  ])("gives focus back to the control that %s reached from page %i to %s", (_, from, typed, reached, expected) => {
    const { rerender } = renderPagination({ currentPage: from });
    // The first Previous button is the phone layout's, which a desktop browser does not show.
    const control = (name: string) => screen.getAllByLabelText(name).at(-1)!;
    jumpInput().focus();
    fireEvent.change(jumpInput(), { target: { value: typed } });
    control(reached).focus();
    rerender({ currentPage: from, isLoading: true });
    // A browser drops focus from a control that turns inert. jsdom keeps it.
    control(reached).blur();
    expect(document.activeElement).toBe(document.body);
    rerender({ currentPage: Number(typed), hasPrev: typed !== "1" });
    expect(document.activeElement).toBe(control(expected));
  });

  it("leaves focus alone when the user moved on while the page loaded", () => {
    const { rerender } = renderPagination();
    const elsewhere = document.body.appendChild(document.createElement("input"));
    onTestFinished(() => elsewhere.remove());
    jumpInput().focus();
    fireEvent.change(jumpInput(), { target: { value: "6" } });
    screen.getAllByLabelText("Previous page").at(-1)!.focus();
    rerender({ isLoading: true });
    elsewhere.focus();
    rerender({ currentPage: 6 });
    expect(document.activeElement).toBe(elsewhere);
  });

  it("follows the current page when it changes elsewhere", () => {
    const { rerender } = renderPagination();
    rerender({ currentPage: 6 });
    expect(jumpInput().value).toBe("6");
  });

  it("calls onPageChange from Previous, Next and the page buttons", () => {
    const { props } = renderPagination();
    fireEvent.click(screen.getAllByRole("button", { name: "Previous page" })[0]!);
    fireEvent.click(screen.getAllByRole("button", { name: "Next page" })[0]!);
    fireEvent.click(screen.getByRole("button", { name: "Page 7" }));
    expect(vi.mocked(props.onPageChange).mock.calls).toEqual([[4], [6], [7]]);
  });

  it("shows an approximate count without page numbers or the jump box", () => {
    renderPagination({ totalCountIsApproximate: true, currentPage: 2, totalCount: 500 });
    expect(screen.getByText(/of about/).textContent).toBe("11–20 of about 500");
    expect(screen.queryByRole("button", { name: /^Page \d+$/ })).toBeNull();
    expect(screen.queryByLabelText("Jump to page number")).toBeNull();
    expect(screen.getByText("Page 2")).toBeTruthy();
  });

  it("locks navigation for signed-out users and links to sign in", () => {
    renderPagination({ isLimited: true, lockNavigation: true, signInHref: "/login" });
    for (const name of ["Previous page", "Next page", "Page 4"]) {
      for (const button of screen.getAllByRole("button", { name })) {
        expect((button as HTMLButtonElement).disabled).toBe(true);
      }
    }
    expect(jumpInput().disabled).toBe(true);
    expect(screen.getByRole("link", { name: "Sign in" }).getAttribute("href")).toBe("/login");
    expect(screen.getByText(/to see more pages/)).toBeTruthy();
  });

  it("keeps navigation when only the page size is limited", () => {
    renderPagination({ isLimited: true, signInHref: "/login" });
    expect(jumpInput().disabled).toBe(false);
    expect(screen.getByText(/to show up to 100 results per page/)).toBeTruthy();
  });
});
