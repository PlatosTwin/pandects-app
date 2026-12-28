// @vitest-environment jsdom
import { QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { useIsMobile } from "@/hooks/use-mobile";
import { createQueryClient } from "@/lib/query-client";
import Search from "../Search";

vi.mock("@/hooks/use-mobile", () => ({ useIsMobile: vi.fn() }));
vi.mock("@/hooks/use-auth", () => ({ useAuth: () => ({ status: "anonymous" }) }));
vi.mock("@/lib/auth-fetch", () => ({
  authFetch: async (url: string) => Response.json(
    /taxonomy|filter-options/.test(url)
      ? {}
      : { page: 1, total_count: 0, results: [], access: { tier: "anonymous" } },
  ),
}));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function showSearch(path: string, mobile = true) {
  vi.stubGlobal("scrollTo", vi.fn());
  vi.mocked(useIsMobile).mockReturnValue(mobile);
  render(
    <QueryClientProvider client={createQueryClient()}>
      <MemoryRouter initialEntries={[path]}>
        <Search />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

it("summarizes a linked phone search, preserves the filters, and focuses the field on Edit", async () => {
  showSearch("/search?q=reverse+termination+fee&year=2024");
  const summary = await screen.findByRole("button", {
    name: /Edit search: Sections · “reverse termination fee” · 1 filter/,
  });
  expect(screen.queryByRole("searchbox")).toBeNull();
  expect(screen.getByRole("button", { name: "Filters (1)" })).toBeTruthy();
  expect(await screen.findByText("0 sections")).toBeTruthy();
  fireEvent.click(summary);
  const input = screen.getByRole("searchbox");
  expect(document.activeElement).toBe(input);
  fireEvent.change(input, { target: { value: "indemnity" } });
  fireEvent.click(screen.getByRole("button", { name: "Sort ascending" }));
  expect(screen.getByRole("searchbox")).toBe(screen.getByDisplayValue("indemnity"));
  fireEvent.click(screen.getByRole("button", { name: "Search" }));
  const updated = screen.getByRole("button", { name: /Edit search: Sections · “indemnity” · 1 filter/ });
  expect(document.activeElement).toBe(updated);
});

it("uses the starter query after leaving an unfinished draft", async () => {
  showSearch("/search");
  const input = screen.getByRole("searchbox");
  fireEvent.focus(input);
  fireEvent.change(input, { target: { value: "draft" } });
  fireEvent.click(await screen.findByRole("link", { name: /^Reverse termination fee/ }));
  const summary = await screen.findByRole("button", { name: /Edit search: Sections · “reverse termination fee”/ });
  fireEvent.click(summary);
  expect(screen.getByDisplayValue("reverse termination fee")).toBeTruthy();
});

it("keeps the editor open for invalid input and folds it only on a valid submit", async () => {
  showSearch("/search");
  const input = screen.getByRole("searchbox");
  fireEvent.change(input, { target: { value: "the" } });
  fireEvent.submit(screen.getByRole("search"));
  expect(screen.getByRole("alert").textContent).toMatch(/longer word/);
  fireEvent.change(input, { target: { value: "guarantee" } });
  fireEvent.submit(screen.getByRole("search"));
  expect(await screen.findByRole("button", { name: /Edit search: Sections · “guarantee”/ })).toBeTruthy();
});

it("focuses the selected mode when editing a tax search with no keyword field", async () => {
  showSearch("/search?mode=tax&year=2025");
  fireEvent.click(await screen.findByRole("button", { name: /Edit search: Tax · 1 filter/ }));
  expect(document.activeElement).toBe(screen.getByRole("radio", { name: "Tax" }));
});

it("leaves the full query bar in place on desktop", async () => {
  showSearch("/search?q=termination", false);
  expect(await screen.findByText("0 sections")).toBeTruthy();
  expect(screen.getByDisplayValue("termination")).toBeTruthy();
  expect(screen.queryByRole("button", { name: /Edit search/ })).toBeNull();
});
