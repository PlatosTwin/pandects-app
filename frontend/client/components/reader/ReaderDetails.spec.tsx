// @vitest-environment jsdom
/** The Details panel links to the structure chart only when it is given one. */
import { cleanup, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it } from "vitest";

import { isTransactionChartsEnabled, transactionStructureHref } from "@/lib/transaction-charts";

import { ReaderDetails } from "./ReaderDetails";

afterEach(() => {
  cleanup();
  window.localStorage.clear();
});

const metadata = [{ label: "Target", value: "Twitter, Inc." }];

describe("ReaderDetails", () => {
  it("shows no structure link by default", () => {
    render(
      <MemoryRouter>
        <ReaderDetails metadata={metadata} />
      </MemoryRouter>,
    );
    expect(screen.queryByRole("link", { name: "View transaction structure" })).toBeNull();
  });

  it("links to the structure page when the agreement has a chart", () => {
    const href = transactionStructureHref("d6c15dc7-cda7-5d37-8117-b09110544323");
    render(
      <MemoryRouter>
        <ReaderDetails metadata={metadata} structureHref={href} />
      </MemoryRouter>,
    );
    const link = screen.getByRole("link", { name: "View transaction structure" });
    expect(link.getAttribute("href")).toBe(
      "/agreements/d6c15dc7-cda7-5d37-8117-b09110544323/transaction-structure",
    );
  });
});

describe("isTransactionChartsEnabled", () => {
  it("is off until this browser turns it on", () => {
    expect(isTransactionChartsEnabled()).toBe(false);
    window.localStorage.setItem("pandects.transactionCharts", "1");
    expect(isTransactionChartsEnabled()).toBe(true);
  });
});
