// @vitest-environment jsdom
import { useSyncExternalStore } from "react";
import { QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { createMemoryRouter, RouterProvider, useLocation, type Location } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { loadCompareClauses, stashCompareClauses } from "@/lib/tax-compare-handoff";
import type { TaxClauseSearchResult } from "@shared/tax-clauses";
import { ReaderBackLink } from "@/components/reader/ReaderBackLink";
import { DraftOwnerContext } from "@/hooks/use-draft-owner";
import { parseAgreementOrigin } from "@/lib/agreement-links";
import { createQueryClient } from "@/lib/query-client";
import Search from "./Search";
import TaxClauseCompare from "./TaxClauseCompare";

vi.mock("@/hooks/use-mobile", () => ({ useIsMobile: () => false }));
const session = vi.hoisted(() => ({
  user: null as string | null | undefined,
  listeners: new Set<() => void>(),
}));
vi.mock("@/hooks/use-auth", () => ({ useAuth: () => {
  const user = useSyncExternalStore((listener) => {
    session.listeners.add(listener);
    return () => session.listeners.delete(listener);
  }, () => session.user);
  return {
    status: user ? "authenticated" : user === null ? "anonymous" : "loading",
    user: user ? { id: user } : null,
  };
} }));
vi.mock("@/components/StarButton", () => ({ StarButton: () => null }));
vi.mock("@/lib/auth-fetch", () => ({
  authFetch: async (input: string) => {
    const url = new URL(input, "https://example.test");
    if (!url.pathname.endsWith("/v1/tax-clauses")) return Response.json({});
    const year = Number(url.searchParams.get("year"));
    const results = ["A", "B"].map(id => ({ ...clause(id + year, "transfer"), year }));
    return Response.json({ page: 1, total_count: 2, results, access: { tier: "anonymous" } });
  },
}));

afterEach(() => {
  cleanup();
  session.user = null;
  vi.unstubAllGlobals();
  window.sessionStorage.clear();
  Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView");
});

function clause(id: string, type: string): TaxClauseSearchResult {
  return {
    id, clause_uuid: id, agreement_uuid: id, section_uuid: id,
    clause_text: type === "transfer" ? "Seller pays transfer taxes." : "Buyer files returns.",
    tax_standard_ids: [type], tax_standard_id_labels: { [type]: type },
    target: id, acquirer: "Buyer", year: 2024, verified: true, anchor_label: null,
    source_method: null, context_type: "operative", transaction_price_total: null,
    transaction_consideration: null, deal_status: null, deal_type: null,
    target_counsel: null, acquirer_counsel: null,
  };
}

function ReaderLink() {
  const { search } = useLocation();
  return <ReaderBackLink origin={parseAgreementOrigin(new URLSearchParams(search).get("from"))} compact={false} />;
}

function showComparison(clauses: TaxClauseSearchResult[]) {
  const router = createMemoryRouter([
    { path: "/compare/tax", element: <TaxClauseCompare /> },
    { path: "/agreements/:id", Component: ReaderLink },
  ], { initialEntries: [{ pathname: "/compare/tax", state: { taxComparison: stashCompareClauses(clauses) } }] });
  render(<RouterProvider router={router} />);
  return router;
}

it("says why a copied link has no clauses, and leads back to its search", () => {
  const router = createMemoryRouter([{ path: "/compare/tax", element: <TaxClauseCompare /> }], {
    initialEntries: ["/compare/tax?from=%2Fsearch%3Fmode%3Dtax%26year%3D2024"],
  });
  render(<RouterProvider router={router} />);
  expect(screen.getByText(/stays in the tab where you made it, so a link to this page does not carry the clauses/)).toBeTruthy();
  expect(screen.getByRole("link", { name: "Back to tax search" }).getAttribute("href")).toBe("/search?mode=tax&year=2024");
});

it("keeps both sources in order and highlights a shared phrase in each column", async () => {
  const first = { ...clause("A", "transfer"), anchor_label: "4.2" };
  const second = { ...clause("B", "transfer"), target: "Company with a longer name", clause_text: "Here, seller pays transfer taxes." };
  const router = showComparison([first, second, clause("C", "returns")]);
  const region = within(screen.getByRole("region", { name: "Clauses" }));
  const columns = region.getAllByRole("listitem");
  expect(columns).toHaveLength(3);
  expect(within(columns[0]).getByText("Clause 4.2")).toBeTruthy();
  expect(within(columns[1]).getByRole("heading").textContent).toContain(second.target);
  expect(region.getAllByRole("link").map(link => link.getAttribute("href")?.split("?")[0]))
    .toEqual(["/agreements/A", "/agreements/B", "/agreements/C"]);
  fireEvent.click(screen.getByRole("button", { name: /seller pays transfer taxes/ }));
  expect(columns.map(column => column.querySelector("mark")?.textContent))
    .toEqual(["Seller pays transfer taxes", "seller pays transfer taxes", undefined]);
  expect(region.getAllByRole("button").map(button => button.getAttribute("aria-label"))).toEqual([
    "Remove from compare: A, Acquirer: Buyer, Clause 4.2",
    "Remove from compare: Company with a longer name, Acquirer: Buyer",
    "Remove from compare: C, Acquirer: Buyer",
  ]);
  screen.getByRole("button", { name: "Clear highlight" }).focus();
  fireEvent.click(screen.getByRole("button", { name: "Clear highlight" }));
  await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("button", { name: /seller pays transfer taxes/ })));
  expect(columns.every(column => !column.querySelector("mark"))).toBe(true);
  fireEvent.click(within(columns[1]).getByRole("button", { name: /^Remove from compare/ }));
  expect(loadCompareClauses(router.state.location.state.taxComparison).map(item => item.id)).toEqual(["A", "C"]);
  expect(document.activeElement).toBe(within(columns[2]).getByRole("button", { name: /^Remove from compare/ }));
  expect(region.getAllByRole("listitem")).toHaveLength(2);
  fireEvent.click(screen.getByRole("button", { name: "Clear all" }));
  expect(loadCompareClauses(router.state.location.state.taxComparison)).toEqual([]);
  expect(document.activeElement).toBe(screen.getByRole("link", { name: "Back to tax search" }));
  expect(screen.getByRole("link", { name: "Back to tax search" }).getAttribute("href")).toBe("/search?mode=tax");
});

it("keeps remaining clauses visible when the filtered type and shared phrase disappear", async () => {
  Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
  const clauses = [clause("A", "transfer"), clause("B", "transfer"), clause("C", "returns")];
  const router = showComparison(clauses);
  const type = screen.getByRole("combobox", { name: "Filter by tax type" });
  fireEvent.keyDown(type, { key: "ArrowDown" });
  fireEvent.click(await screen.findByRole("option", { name: "transfer" }));
  expect(screen.queryByText("Buyer files returns.")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: /seller pays transfer taxes/ }));
  expect(screen.getByText(/highlighting/)).toBeTruthy();
  fireEvent.click(screen.getAllByRole("button", { name: /^Remove from compare/ })[0]);
  expect(screen.queryByText(/highlighting/)).toBeNull();
  expect(screen.getByRole("button", { name: "Show all 2 clauses to compare" })).toBeTruthy();
  fireEvent.click(screen.getAllByRole("button", { name: /^Remove from compare/ })[0]);
  expect(screen.getByText("Buyer files returns.")).toBeTruthy();
  expect(document.activeElement).toBe(type);
  expect(loadCompareClauses(router.state.location.state.taxComparison).map((item) => item.id)).toEqual(["C"]);
});

it("returns focus to the tax filter when Show all disappears", async () => {
  Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
  showComparison([clause("A", "transfer"), clause("B", "returns")]);
  const type = screen.getByRole("combobox", { name: "Filter by tax type" });
  fireEvent.keyDown(type, { key: "ArrowDown" });
  fireEvent.click(await screen.findByRole("option", { name: "transfer" }));
  const showAll = screen.getByRole("button", { name: "Show all 2 clauses to compare" });
  showAll.focus();
  fireEvent.click(showAll);
  expect(screen.getAllByRole("button", { name: /^Remove from compare/ })).toHaveLength(2);
  expect(document.activeElement).toBe(type);
});

it("restores the clauses, agreement links and filters for each trip from tax search", async () => {
  vi.stubGlobal("scrollTo", vi.fn());
  const search = (year: number) => `/search?year=${year}&mode=tax`;
  const router = createMemoryRouter([
    { path: "/search", element: <Search /> },
    { path: "/compare/tax", element: <TaxClauseCompare /> },
  ], { initialEntries: [search(2026)] });
  render(
    <QueryClientProvider client={createQueryClient()}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  );

  async function compare(year: number) {
    await screen.findByRole("checkbox", { name: `Select transfer clause from A${year}` });
    fireEvent.click(screen.getByRole("checkbox", { name: "Select all tax clauses on this page" }));
    fireEvent.click(screen.getByRole("button", { name: "Compare (2)" }));
    await screen.findByRole("region", { name: "Clauses" });
    checkComparison(year);
  }

  function checkComparison(year: number) {
    expect(screen.getByRole("link", { name: "Back to tax search" }).getAttribute("href")).toBe(search(year));
    expect(screen.getAllByRole("link", { name: "Open agreement" }).map(link => link.getAttribute("href")?.split("?")[0]))
      .toEqual([`/agreements/A${year}`, `/agreements/B${year}`]);
  }

  await compare(2026);
  fireEvent.click(screen.getByRole("link", { name: "Back to tax search" }));
  await screen.findByRole("search");
  await act(() => router.navigate(search(2025), { replace: true }));
  await compare(2025);
  await act(() => router.navigate(-2));
  checkComparison(2026);
});

function openTaxSearch() {
  vi.stubGlobal("scrollTo", vi.fn());
  const address = "/search?year=2026&mode=tax";
  const routes = [
    { path: "/search", element: <Search /> },
    { path: "/compare/tax", element: <TaxClauseCompare /> },
  ];
  let router = createMemoryRouter(routes, { initialEntries: [address] });
  let owner = 0;
  const app = () => (
    <DraftOwnerContext.Provider value={owner}>
      <QueryClientProvider client={client}>
        <RouterProvider router={router} />
      </QueryClientProvider>
    </DraftOwnerContext.Provider>
  );
  let client = createQueryClient();
  let view = render(app());
  const row = (id: string) => screen.findByRole("checkbox", { name: `Select transfer clause from ${id}2026` });
  const comparison = () => screen.findByRole("region", { name: "Clauses" });
  return {
    address, row, comparison,
    navigate: (to: string) => act(() => router.navigate(to)),
    go: (delta: number) => act(() => router.navigate(delta)),
    location: () => router.state.location,
    selection: async () => [await row("A"), await row("B")].map((box) => box.getAttribute("aria-checked")),
    selectAll: async () => {
      await row("A");
      fireEvent.click(screen.getByRole("checkbox", { name: "Select all tax clauses on this page" }));
    },
    compare: async () => {
      fireEvent.click(screen.getByRole("button", { name: "Compare (2)" }));
      await comparison();
    },
    backLink: () => fireEvent.click(screen.getByRole("link", { name: "Back to tax search" })),
    /** The first answer after a load keeps the draft owner. A later change of account does not. */
    signIn: (user: string | null) => {
      if (session.user !== undefined) owner += 1;
      act(() => {
        session.user = user;
        session.listeners.forEach((listener) => listener());
      });
      view.rerender(app());
    },
    /** A reload keeps the history entries and the tab's storage. The identity check starts over. */
    reload: (entries: Location[]) => {
      view.unmount();
      session.user = undefined;
      owner = 0;
      client = createQueryClient();
      router = createMemoryRouter(routes, { initialEntries: entries, initialIndex: entries.length - 1 });
      view = render(app());
    },
  };
}

it("keeps the selected clauses on the way back from a comparison, but not for a new visit or another account", async () => {
  const tab = openTaxSearch();
  await tab.selectAll();
  await tab.compare();
  await tab.go(-1);
  await waitFor(async () => expect(await tab.selection()).toEqual(["true", "true"]));

  // The page's own link does the same, and leaves out a clause removed there.
  await tab.compare();
  fireEvent.click(screen.getAllByRole("button", { name: /^Remove from compare/ })[0]);
  tab.backLink();
  await waitFor(async () => expect(await tab.selection()).toEqual(["false", "true"]));

  // A new search drops it, and so does a later visit to the same address.
  await tab.navigate("/search?year=2025&mode=tax");
  await screen.findByRole("checkbox", { name: "Select transfer clause from A2025" });
  await tab.navigate(tab.address);
  expect(await tab.selection()).toEqual(["false", "false"]);

  await tab.selectAll();
  await tab.compare();
  await tab.navigate(tab.address);
  expect(await tab.selection()).toEqual(["false", "false"]);

  await tab.selectAll();
  await tab.compare();
  tab.signIn("second");
  await tab.go(-1);
  expect(await tab.selection()).toEqual(["false", "false"]);

  fireEvent.click(await tab.row("A"));
  tab.signIn("third");
  expect(await tab.selection()).toEqual(["false", "false"]);
});

it.each([
  ["on the comparison", ["first"], true],
  ["after the way back", ["first"], true],
  ["on the comparison, as a guest", [null], true],
  ["on the comparison, before another account signs in", ["first", "second"], false],
] as const)("keeps clauses that were selected before the session check answered: %s", async (when, users, kept) => {
  session.user = undefined;
  const tab = openTaxSearch();
  await tab.selectAll();
  await tab.compare();
  if (when !== "after the way back") users.forEach(tab.signIn);
  await tab.go(-1);
  if (when === "after the way back") {
    expect(await tab.selection()).toEqual(["false", "false"]);
    users.forEach(tab.signIn);
  }
  if (kept) await waitFor(async () => expect(await tab.selection()).toEqual(["true", "true"]));
  else expect(await tab.selection()).toEqual(["false", "false"]);
});

it("keeps the selected clauses for each way back from the same comparison", async () => {
  const tab = openTaxSearch();
  await tab.selectAll();
  await tab.compare();
  await tab.go(-1);
  await waitFor(async () => expect(await tab.selection()).toEqual(["true", "true"]));
  await tab.go(1);
  await tab.comparison();
  await tab.go(-1);
  await waitFor(async () => expect(await tab.selection()).toEqual(["true", "true"]));

  await tab.go(1);
  await tab.comparison();
  tab.backLink();
  await waitFor(async () => expect(await tab.selection()).toEqual(["true", "true"]));
  await tab.go(-1);
  await tab.comparison();
  tab.backLink();
  await waitFor(async () => expect(await tab.selection()).toEqual(["true", "true"]));
});

it("returns the selection that the user last left on the search, not an earlier one", async () => {
  const tab = openTaxSearch();
  await tab.selectAll();
  await tab.compare();
  await tab.go(-1);
  await waitFor(async () => expect(await tab.selection()).toEqual(["true", "true"]));
  fireEvent.click(await tab.row("A"));
  await tab.go(1);
  await tab.comparison();
  await tab.go(-1);
  await waitFor(async () => expect(await tab.selection()).toEqual(["false", "true"]));

  fireEvent.click(screen.getByRole("button", { name: "Clear selection" }));
  await tab.go(1);
  await tab.comparison();
  await tab.go(-1);
  expect(await tab.selection()).toEqual(["false", "false"]);
  await tab.go(1);
  await tab.comparison();
  tab.backLink();
  expect(await tab.selection()).toEqual(["false", "false"]);
});

it.each(["Back", "the page's link"])("keeps the selected clauses after a reload of the comparison, for the same account only, by %s", async (way) => {
  session.user = "first";
  const tab = openTaxSearch();
  const search = tab.location();
  await tab.selectAll();
  await tab.compare();
  const comparison = tab.location();
  const leave = async () => {
    await tab.comparison();
    if (way === "Back") await tab.go(-1);
    else tab.backLink();
  };

  tab.reload([search, comparison]);
  await leave();
  expect(await tab.selection()).toEqual(["false", "false"]);
  tab.signIn("first");
  await waitFor(async () => expect(await tab.selection()).toEqual(["true", "true"]));

  tab.reload([search, comparison]);
  await leave();
  expect(await tab.selection()).toEqual(["false", "false"]);
  tab.signIn("second");
  expect(await tab.selection()).toEqual(["false", "false"]);

  // What the second account selects stays with that account.
  fireEvent.click(await tab.row("A"));
  tab.reload([search, comparison]);
  await leave();
  tab.signIn("first");
  await waitFor(async () => expect(await tab.selection()).toEqual(["true", "true"]));
});

it("returns from the reader to the same selection, even when another selection has the same search", async () => {
  const router = showComparison([clause("first", "transfer"), clause("second", "returns")]);
  fireEvent.click(screen.getAllByRole("link", { name: "Open agreement" })[0]);
  const back = await screen.findByRole("link", { name: "Back to comparison" });
  expect(back.getAttribute("href")).not.toContain("second");
  stashCompareClauses([clause("other", "transfer")]);
  fireEvent.click(back);
  await screen.findByRole("region", { name: "Clauses" });
  expect(screen.getByText("Buyer files returns.")).toBeTruthy();

  fireEvent.click(screen.getAllByRole("button", { name: /^Remove from compare/ })[0]);
  const entry = router.state.location;
  await act(() => router.navigate(-2));
  expect(screen.getAllByRole("link", { name: "Open agreement" })).toHaveLength(2);
  cleanup();
  const reloaded = createMemoryRouter([{ path: "/compare/tax", element: <TaxClauseCompare /> }], {
    initialEntries: [entry],
  });
  render(<RouterProvider router={reloaded} />);
  expect(screen.queryByText("Seller pays transfer taxes.")).toBeNull();
  expect(screen.getByText("Buyer files returns.")).toBeTruthy();
});

it.each([[60, "60"], [61, "top 60"]])("does not print the list limit as the total for %i shared phrases", (count, label) => {
  // Each run of three words is one shared phrase. The word "the" cannot start or end one.
  const clause_text = Array.from({ length: count }, (_, i) => `the a${i}x b${i}x c${i}x the`).join(" ");
  showComparison([
    { ...clause("A", "transfer"), clause_text },
    // The other clause has the same runs in reverse order, so no longer phrase is shared.
    { ...clause("B", "transfer"), clause_text: clause_text.split(" the the ").map(run => run.replace(/^the | the$/g, "")).reverse().map(run => `the ${run} the`).join(" ") },
  ]);
  expect(screen.getByRole("heading", { name: /^Common drafting phrases/ }).textContent).toBe(`Common drafting phrases ${label}`);
  expect(screen.getAllByRole("button", { name: /a\d+x b\d+x c\d+x/ })).toHaveLength(60);
});
