// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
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
  fireEvent.click(screen.getAllByRole("button", { name: "Remove from compare" })[0]);
  expect(screen.getByText("Buyer files returns.")).toBeTruthy();
  expect(loadCompareClauses().map((item) => item.id)).toEqual(["C"]);
});
