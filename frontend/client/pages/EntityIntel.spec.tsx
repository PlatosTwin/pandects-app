// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { EntityDeal, EntityProfile } from "@shared/entities";
import { ApiError } from "@/lib/api/client";
import { sortDeals } from "./intel/EntityDeals";
import EntityIntel from "./EntityIntel";

const state = vi.hoisted(() => ({ result: {} as Record<string, unknown> }));
vi.mock("@/hooks/use-entities", () => ({
  useEntityProfile: () => state.result,
  useEntityNames: () => ({ data: undefined }),
}));
vi.mock("@/hooks/use-mobile", () => ({ useIsMobile: () => false }));

afterEach(cleanup);

const deal = (id: string, over: Partial<EntityDeal> = {}): EntityDeal => ({
  agreement_uuid: id,
  year: 2020,
  filing_date: "2020-01-01",
  target: `Target ${id}`,
  acquirer: "Buyer Inc.",
  value: 1_000_000_000,
  deal_type: "merger",
  deal_status: "complete",
  roles: ["acquirer"],
  target_counsel: ["Gamma"],
  acquirer_counsel: ["Alpha"],
  ...over,
});

const profile: EntityProfile = {
  kind: "company",
  slug: "buyer-inc",
  name: "Buyer Inc.",
  printed_names: ["Buyer Inc."],
  deal_count: 2,
  target_count: 1,
  acquirer_count: 1,
  value: { reported_count: 1, total: 1_000_000_000, median: 1_000_000_000, largest: 1_000_000_000, largest_agreement_uuid: "a" },
  years: [{ year: 2020, deals: 2, target: 1, acquirer: 1, reported_count: 1, reported_value: 1_000_000_000 }],
  parties: [],
  party_count: 0,
  counsel: [{ name: "Alpha", slug: "alpha", deal_count: 2 }],
  counsel_count: 1,
  opposing_counsel: [],
  opposing_counsel_count: 0,
  deals: [deal("a"), deal("b", { value: null, roles: ["target"], target: "Buyer Inc.", acquirer: "Parent Co" })],
};

const show = (path = "/intel/company/buyer-inc") =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path="/intel/:kind/:slug" element={<EntityIntel />} />
      </Routes>
    </MemoryRouter>,
  );

describe("EntityIntel", () => {
  it("shows the totals with the number of deals behind the money", () => {
    state.result = { data: profile };
    show();
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("Buyer Inc.");
    expect(screen.getByText("Total across the 1 of 2 deals with a value")).toBeTruthy();
    expect(screen.getByRole("link", { name: "Alpha" }).getAttribute("href")).toBe("/intel/firm/alpha");
  });

  it("filters the deal list by role and marks an unreported value", () => {
    state.result = { data: profile };
    show();
    const table = screen.getByRole("table");
    expect(within(table).getByText("Not reported")).toBeTruthy();
    fireEvent.click(screen.getByRole("radio", { name: "As target 1" }));
    expect(within(screen.getByRole("table")).getAllByRole("row")).toHaveLength(2);
    expect(within(screen.getByRole("table")).getByText("Parent Co")).toBeTruthy();
  });

  it("says when a name has no page", () => {
    state.result = { error: new ApiError({ status: 404, code: "not_found", message: "No profile." }) };
    show();
    expect(screen.getByText("No intel page for this name")).toBeTruthy();
  });

  it("refuses a kind it does not know", () => {
    state.result = {};
    show("/intel/person/someone");
    expect(screen.getByText("No intel page for this name")).toBeTruthy();
  });
});

describe("sortDeals", () => {
  it("keeps deals without a value last in both directions", () => {
    const deals = [deal("none", { value: null }), deal("low", { value: 1 }), deal("high", { value: 2 })];
    const order = (ascending: boolean) =>
      sortDeals(deals, { by: "value", ascending }).map((item) => item.agreement_uuid);
    expect(order(false)).toEqual(["high", "low", "none"]);
    expect(order(true)).toEqual(["low", "high", "none"]);
  });
});
