// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { clearCompareClauses, loadCompareClauses, stashCompareClauses } from "@/lib/tax-compare-handoff";
import type { TaxClauseSearchResult } from "@shared/tax-clauses";
import TaxClauseCompare from "./TaxClauseCompare";

afterEach(() => {
  cleanup();
  clearCompareClauses();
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

it("keeps both sources in order and highlights a shared phrase in each column", () => {
  const first = { ...clause("A", "transfer"), anchor_label: "4.2" };
  const second = { ...clause("B", "transfer"), target: "Company with a longer name", clause_text: "Here, seller pays transfer taxes." };
  stashCompareClauses([first, second, clause("C", "returns")]);
  render(<MemoryRouter initialEntries={["/compare/tax?from=%2Fsearch%3Fmode%3Dtax"]}><TaxClauseCompare /></MemoryRouter>);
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
  fireEvent.click(screen.getByRole("button", { name: "Clear highlight" }));
  expect(columns.every(column => !column.querySelector("mark"))).toBe(true);
  fireEvent.click(within(columns[1]).getByRole("button", { name: "Remove from compare" }));
  expect(loadCompareClauses().map(item => item.id)).toEqual(["A", "C"]);
  expect(document.activeElement).toBe(within(columns[2]).getByRole("button", { name: "Remove from compare" }));
  expect(region.getAllByRole("listitem")).toHaveLength(2);
  fireEvent.click(screen.getByRole("button", { name: "Clear all" }));
  expect(loadCompareClauses()).toEqual([]);
  expect(document.activeElement).toBe(screen.getByRole("link", { name: "Back to tax search" }));
  expect(screen.getByRole("link", { name: "Back to tax search" }).getAttribute("href")).toBe("/search?mode=tax");
});

it("keeps remaining clauses visible when the filtered type and shared phrase disappear", async () => {
  Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
  const clauses = [clause("A", "transfer"), clause("B", "transfer"), clause("C", "returns")];
  stashCompareClauses(clauses);
  render(<MemoryRouter><TaxClauseCompare /></MemoryRouter>);
  const type = screen.getByRole("combobox", { name: "Filter by tax type" });
  fireEvent.keyDown(type, { key: "ArrowDown" });
  fireEvent.click(await screen.findByRole("option", { name: "transfer" }));
  expect(screen.queryByText("Buyer files returns.")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: /seller pays transfer taxes/ }));
  expect(screen.getByText(/highlighting/)).toBeTruthy();
  fireEvent.click(screen.getAllByRole("button", { name: "Remove from compare" })[0]);
  expect(screen.queryByText(/highlighting/)).toBeNull();
  expect(screen.getByRole("button", { name: "Show all 2 clauses to compare" })).toBeTruthy();
  fireEvent.click(screen.getAllByRole("button", { name: "Remove from compare" })[0]);
  expect(screen.getByText("Buyer files returns.")).toBeTruthy();
  expect(loadCompareClauses().map((item) => item.id)).toEqual(["C"]);
});
