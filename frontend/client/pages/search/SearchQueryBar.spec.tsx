// @vitest-environment jsdom
import { QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { hydrateRoot, type Root } from "react-dom/client";
import { renderToString } from "react-dom/server";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it, onTestFinished, vi } from "vitest";
import { useIsMobile } from "@/hooks/use-mobile";
import { authFetch } from "@/lib/auth-fetch";
import { createQueryClient } from "@/lib/query-client";
import Search from "../Search";

vi.mock("@/hooks/use-mobile", () => ({ useIsMobile: vi.fn() }));
vi.mock("@/hooks/use-auth", () => ({ useAuth: () => ({ status: "anonymous" }) }));
vi.mock("@/lib/auth-fetch", () => ({
  authFetch: vi.fn(async (url: string) => Response.json(
    /taxonomy|filter-options/.test(url)
      ? {}
      : { page: 1, total_count: 0, results: [], access: { tier: "anonymous" } },
  )),
}));

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function showSearch(path: string, mobile = true) {
  vi.stubGlobal("scrollTo", vi.fn());
  vi.mocked(useIsMobile).mockReturnValue(mobile);
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { retry: false } });
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <Search />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

it("holds the query fields until hydration, so that typed text is not erased", async () => {
  vi.stubGlobal("scrollTo", vi.fn());
  vi.mocked(useIsMobile).mockReturnValue(false);
  const client = createQueryClient();
  const page = (
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={["/search"]}>
        <Search />
      </MemoryRouter>
    </QueryClientProvider>
  );
  const container = document.body.appendChild(document.createElement("div"));
  container.innerHTML = renderToString(page);
  const disabled = () => ['input[aria-label="Keyword"]', 'button[aria-label="Search"]']
    .map((selector) => container.querySelector<HTMLInputElement | HTMLButtonElement>(selector)!.disabled);
  expect(disabled()).toEqual([true, true]);
  // No other control of the served form can send it.
  expect(container.querySelectorAll('form[role=search] button:not([type="button"]):not(:disabled)')).toHaveLength(0);
  let root!: Root;
  await act(async () => { root = hydrateRoot(container, page); });
  expect(disabled()).toEqual([false, false]);
  act(() => root.unmount());
  container.remove();
});

it("lets the query and result bars scroll off a short landscape screen", () => {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: query === "(height < 32rem)",
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
  showSearch("/search?mode=transactions", false);
  const workspace = screen.getByRole("searchbox").closest<HTMLElement>("[style*='--search-bar-h']");
  expect(workspace?.style.getPropertyValue("--search-bar-position")).toEqual("static");
  expect(workspace?.style.getPropertyValue("--search-bar-h")).toEqual("0px");
});

it("shows a failed tax taxonomy load and retries without losing the current filter", async () => {
  const fetch = vi.mocked(authFetch);
  const original = fetch.getMockImplementation()!;
  let attempts = 0;
  fetch.mockImplementation(async (input, init) => {
    if (!String(input).includes("/taxonomy/tax-clauses")) return original(input, init);
    attempts++;
    if (attempts === 1) return new Response(null, { status: 503 });
    return Response.json({ "Transfer taxes": "tax.transfer" });
  });
  try {
    showSearch("/search?mode=tax&standard_id=tax.transfer", false);
    fireEvent.click(await screen.findByRole("button", { name: "Retry tax clause types" }));
    expect(await screen.findByRole("button", { name: "Tax clause type: Transfer taxes" })).toBeTruthy();
    expect(screen.queryByText(/couldn't load tax clause types/i)).toBeNull();
  } finally {
    fetch.mockImplementation(original);
  }
});

it("offers another try for a keyword search that ran out of time, but not for a bad filter", async () => {
  const fetch = vi.mocked(authFetch);
  const original = fetch.getMockImplementation()!;
  let message = "text_query matched too many sections to rank within the time limit. Use a longer or more distinctive "
    + "phrase, or search one month at a time with filed_after, filed_before and sort_by=year. To find the words in any "
    + "order, use text_match_mode=all_terms.";
  fetch.mockImplementation(async (input, init) => /taxonomy|filter-options/.test(String(input))
    ? original(input, init)
    : Response.json({ error: "validation_error", message }, { status: 422 }));
  try {
    showSearch("/search?q=the+company", false);
    const retry = await screen.findByRole("button", { name: "Try again", hidden: true });
    expect(document.body.textContent).toMatch(/longer or less common phrase, or switch to All words/);
    expect(document.body.textContent).not.toMatch(/text_query|filed_after/);
    message = "Bad filter.";
    fireEvent.click(retry);
    expect((await screen.findAllByText(/could not run: Bad filter/)).length).toBeGreaterThan(0);
    expect(screen.queryByRole("button", { name: "Try again", hidden: true })).toBeNull();
  } finally {
    fetch.mockImplementation(original);
  }
});

it("offers another try when a search without a keyword runs out of time", async () => {
  const fetch = vi.mocked(authFetch);
  const original = fetch.getMockImplementation()!;
  const message = "This search took too long. Add a filter such as a year.";
  let slow = true;
  fetch.mockImplementation(async (input, init) => /taxonomy|filter-options/.test(String(input)) || !slow
    ? original(input, init)
    : Response.json({ error: "validation_error", message }, { status: 422 }));
  try {
    showSearch("/search?year=2024", false);
    const retry = await screen.findByRole("button", { name: "Try again", hidden: true });
    expect(screen.getByRole("alert").textContent).toContain(message);
    expect(document.body.textContent).not.toMatch(/couldn't run|could not run|phrase matches/);
    slow = false;
    fireEvent.click(retry);
    expect(await screen.findByText("0 sections")).toBeTruthy();
  } finally {
    fetch.mockImplementation(original);
  }
});

it("opens the Tax taxonomy from the Tax query bar", () => {
  showSearch("/search?mode=tax", false);
  const link = screen.getByRole("link", { name: /About the clause taxonomy/ });
  expect(link.getAttribute("href")).toBe("/taxonomy?tab=tax");
});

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

it.each(["Close", "Escape"])("folds the phone form with %s without a new search", async (way) => {
  showSearch("/search?q=reverse+termination+fee&page=3");
  const summary = () => screen.getByRole("button", { name: /Edit search: Sections · “reverse termination fee”/ });
  await screen.findByRole("button", { name: /Edit search/ });
  const searches = () => vi.mocked(authFetch).mock.calls.filter(([url]) => String(url).includes("v1/sections"));
  await waitFor(() => expect(searches().length).toBeGreaterThan(0));
  fireEvent.click(summary());
  const input = screen.getByRole<HTMLInputElement>("searchbox");
  fireEvent.change(input, { target: { value: "indemnity" } });
  const sent = searches().length;
  // Escape that the browser saw as unhandled would also clear the field.
  if (way === "Escape") expect(fireEvent.keyDown(input, { key: "Escape" })).toBe(false);
  else fireEvent.click(screen.getByRole("button", { name: "Close" }));
  expect(document.activeElement).toBe(summary());
  expect(searches()).toHaveLength(sent);
  expect(searches().at(-1)![0]).toContain("page=3");
  fireEvent.click(summary());
  expect(screen.getByDisplayValue("reverse termination fee")).toBeTruthy();
});

it("leaves the phone form open when Escape closes its picker", async () => {
  Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
  onTestFinished(() => { Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView"); });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  showSearch("/search?year=2024");
  fireEvent.click(await screen.findByRole("button", { name: /Edit search/ }));
  fireEvent.click(screen.getByRole("button", { name: /^(Clause type|Choose clause types)/ }));
  const dialog = await screen.findByRole("dialog");
  fireEvent.keyDown(within(dialog).getByRole("heading"), { key: "Escape" });
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  expect(screen.getByRole("searchbox")).toBeTruthy();
});

it.each([
  ["the starter screen", "/search", true],
  ["desktop", "/search?q=termination", false],
])("offers no Close on %s", async (_, path, mobile) => {
  showSearch(path, mobile);
  fireEvent.keyDown(screen.getByRole("searchbox"), { key: "Escape" });
  expect(screen.queryByRole("button", { name: "Close" })).toBeNull();
  expect(screen.getByRole("searchbox")).toBeTruthy();
});

it("moves focus to the results when a starter search takes its link away", async () => {
  showSearch("/search", false);
  const link = await screen.findByRole("link", { name: /^Reverse termination fee/ });
  link.focus();
  fireEvent.click(link);
  await waitFor(() => expect(link.isConnected).toBe(false));
  await waitFor(() => expect(document.activeElement?.id).toBe("search-results"));
});

it("hides the old mobile result count as soon as a filter changes", async () => {
  showSearch("/search?q=termination&year=2024");
  fireEvent.click(await screen.findByRole("button", { name: "Filters (1)" }));
  const button = await screen.findByRole("button", { name: "Show 0 results" });
  fireEvent.click(screen.getByRole("button", { name: "Remove Year filter: 2024" }));
  expect(button.textContent).toBe("Show results");
  expect(await screen.findByRole("button", { name: "Show 0 results" })).toBe(button);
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

it("discards an unsubmitted keyword when a starter has no keyword", async () => {
  showSearch("/search", false);
  fireEvent.change(screen.getByRole("searchbox"), { target: { value: "indemnity" } });
  fireEvent.click(await screen.findByRole("link", { name: /^Deals from 2025/ }));
  expect(await screen.findByText("0 agreements")).toBeTruthy();
  expect(screen.getByRole<HTMLInputElement>("searchbox").value).toBe("");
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

it("returns to the keyword field after a keyboard clear, and leaves a mouse user alone", () => {
  showSearch("/search?q=termination", false);
  const clear = () => screen.getByRole("button", { name: "Clear keyword" });
  fireEvent.click(clear(), { detail: 1 });
  const input = screen.getByRole<HTMLInputElement>("searchbox");
  expect(input.value).toBe("");
  expect(document.activeElement).not.toBe(input);

  fireEvent.change(input, { target: { value: "indemnity" } });
  clear().focus();
  fireEvent.click(clear(), { detail: 0 });
  expect(input.value).toBe("");
  expect(document.activeElement).toBe(input);
});

it("moves focus between Collapse filters and Expand filters", async () => {
  showSearch("/search?mode=transactions", false);
  for (const [used, next] of [["Collapse", "Expand"], ["Expand", "Collapse"]]) {
    const button = await screen.findByRole("button", { name: `${used} filters` });
    button.focus();
    fireEvent.click(button);
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("button", { name: `${next} filters` })));
  }
});
