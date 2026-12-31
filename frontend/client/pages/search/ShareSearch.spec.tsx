// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { createEmptySearchFilters } from "@/lib/url-params";
import type { SearchMode, SearchQueryFilters } from "@shared/search";
import { ShareSearch } from "./ShareSearch";

afterEach(() => {
  cleanup();
  window.history.replaceState(null, "", "/");
  Reflect.deleteProperty(navigator, "clipboard");
});

async function sharedParams(mode: SearchMode, filters: SearchQueryFilters) {
  window.history.replaceState(null, "", "/search?q=private-draft&from=private#excerpt=personal");
  const writeText = vi.fn();
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
  render(<ShareSearch disabled={false} mode={mode} committed={{
    filters: { ...createEmptySearchFilters(), ...filters },
    sortBy: mode === "transactions" ? "value" : "year",
    sortDirection: "asc",
  }} clauseLabels={{}} industryLabels={{}} />);
  fireEvent.click(screen.getByRole("button", { name: "Share search" }));
  fireEvent.click(screen.getByRole("button", { name: "Copy search link" }));
  await waitFor(() => expect(writeText).toHaveBeenCalledOnce());
  const url = new URL(writeText.mock.calls[0][0]);
  expect(url.pathname).toBe("/search");
  expect(url.href).not.toMatch(/private|personal/);
  return url.searchParams;
}

it("preserves the applied keyword, match mode, filters, sort, and page", async () => {
  const params = await sharedParams("transactions", {
    text_query: "A & B", text_match_mode: "all_terms", page: 3, year: ["2022", "2023"],
  });
  expect(params.getAll("year")).toEqual(["2022", "2023"]);
  expect(Object.fromEntries(params)).toMatchObject({
    mode: "transactions", q: "A & B", match: "all_terms", page: "3", sort_by: "value", sort_direction: "asc",
  });
});

it("distinguishes all sections from the starter screen", async () => {
  expect((await sharedParams("sections", {})).get("page")).toBe("1");
});

it("excludes inactive keywords and keeps explicit false on a tax link", async () => {
  const params = await sharedParams("tax", { text_query: "private", include_rep_warranty: false });
  expect(params.get("mode")).toBe("tax");
  expect(params.get("include_rep_warranty")).toBe("false");
  expect(params.has("q")).toBe(false);
});
