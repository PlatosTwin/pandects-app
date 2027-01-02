// @vitest-environment jsdom
/**
 * The structure chart page's two views. Text is the default and shows every
 * step. Figures shows one drawing at a time, keeps its place in the address,
 * and flips with the buttons, the step control and the arrow keys.
 */
import { readFileSync } from "node:fs";
import path from "node:path";

import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
} from "@testing-library/react";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type {
  TransactionChart,
  TransactionChartResponse,
} from "@shared/transaction-chart";

const VMWARE = "e6ef8e96-61a9-57cf-b90f-0f57cf7e7d12";

function loadChart(uuid: string): TransactionChart {
  return JSON.parse(
    readFileSync(
      path.resolve(
        __dirname,
        `../../../backend/transaction_charts/examples/${uuid}.json`,
      ),
      "utf8",
    ),
  ) as TransactionChart;
}

const chart = loadChart(VMWARE);
const response: TransactionChartResponse = {
  agreement_uuid: VMWARE,
  status: "ok",
  chart,
  agreement: {
    target: "VMware, Inc.",
    acquirer: "Broadcom Inc.",
    filing_date: "2022-05-26",
    deal_type: null,
  },
  is_redacted: false,
  hidden_steps: 0,
};

/** What a signed-out reader gets: the first step, as the server cuts it. */
function previewOf(full: TransactionChart): TransactionChartResponse {
  const first = [...full.steps].sort((a, b) => a.order - b.order)[0];
  const shown = (id: string | null) => (id === first.id ? id : null);
  return {
    ...response,
    is_redacted: true,
    hidden_steps: full.steps.length - 1,
    chart: {
      ...full,
      steps: [first],
      summary: "",
      entities: full.entities.map((entity) => ({
        ...entity,
        note: null,
        formed_in: shown(entity.formed_in),
        ceases_in: shown(entity.ceases_in),
      })),
      ownership: full.ownership
        .filter((edge) => edge.from_step === null)
        .map((edge) => ({ ...edge, until_step: shown(edge.until_step) })),
      actions: full.actions.filter((action) => action.step === first.id),
      consideration: full.consideration.filter(
        (item) => item.step === first.id,
      ),
      notes: [],
      uncertainty: [],
    },
  };
}

const served = vi.hoisted(() => ({
  current: null as TransactionChartResponse | null,
}));
vi.mock("@/hooks/use-transaction-chart", () => ({
  useTransactionChart: () => ({
    data: served.current,
    isPending: false,
    error: null,
    refetch: () => undefined,
  }),
}));
vi.mock("@/hooks/use-agreement", () => ({
  useAgreementSections: () => ({ sections: [] }),
}));
const flag = vi.hoisted(() => ({ enabled: true }));
vi.mock("@/lib/transaction-charts", () => ({
  isTransactionChartsEnabled: () => flag.enabled,
}));
vi.mock("@/pages/NotFound", () => ({
  default: () => <h1>Page not found</h1>,
}));

import TransactionStructurePage from "./TransactionStructure";

afterEach(cleanup);
beforeEach(() => {
  served.current = response;
});

/** Shows the address's query, so a test can read it. */
function LocationProbe() {
  return <output data-testid="search">{useLocation().search}</output>;
}
const search = () => screen.getByTestId("search").textContent;

function renderPage(query = "") {
  return render(
    <MemoryRouter
      initialEntries={[`/agreements/${VMWARE}/transaction-structure${query}`]}
    >
      <Routes>
        <Route
          path="/agreements/:agreementUuid/transaction-structure"
          element={
            <>
              <TransactionStructurePage />
              <LocationProbe />
              <input aria-label="Elsewhere" />
            </>
          }
        />
      </Routes>
    </MemoryRouter>,
  );
}

const steps = [...chart.steps].sort((a, b) => a.order - b.order);
const figureHeading = () =>
  document.getElementById("figure-heading")?.textContent;
const drawings = () => screen.getAllByRole("img");
const press = (key: string, target: Element = document.body) =>
  act(() => {
    fireEvent.keyDown(target, { key });
  });

describe("TransactionStructure page", () => {
  it("opens in the text view with every step and its drawing", () => {
    renderPage();

    expect(
      screen.getByRole("radio", { name: "Text" }).getAttribute("data-state"),
    ).toBe("on");
    for (const step of steps) {
      expect(screen.getByRole("heading", { name: step.title })).toBeTruthy();
      expect(screen.getByText(step.description)).toBeTruthy();
    }
    expect(drawings()).toHaveLength(steps.length + 1);
    expect(screen.getByRole("heading", { name: "Parties" })).toBeTruthy();
    expect(screen.queryByRole("navigation", { name: "Figure" })).toBeNull();
  });

  it("switches to one figure at a time and back", () => {
    renderPage();

    fireEvent.click(screen.getByRole("radio", { name: "Figures" }));
    expect(search()).toBe("?view=figures");
    expect(drawings()).toHaveLength(1);
    expect(figureHeading()).toBe(steps[0].title);
    expect(screen.queryByText(steps[0].description)).toBeNull();
    expect(screen.queryByRole("heading", { name: "Parties" })).toBeNull();
    // The reader can use the arrow keys at once.
    expect(document.activeElement?.getAttribute("aria-label")).toBe("Figures");

    fireEvent.click(screen.getByRole("radio", { name: "Text" }));
    expect(search()).toBe("");
    expect(drawings()).toHaveLength(steps.length + 1);
  });

  it("opens the text view at the figure the reader was on", () => {
    const scrolled: string[] = [];
    const original = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = function (this: Element) {
      scrolled.push(this.getAttribute("aria-labelledby") ?? "");
    };
    try {
      renderPage(`?view=figures&step=${steps[1].id}`);
      fireEvent.click(screen.getByRole("radio", { name: "Text" }));
      expect(search()).toBe("");
      expect(scrolled).toEqual([`panel-${steps[1].id}`]);
    } finally {
      Element.prototype.scrollIntoView = original;
    }
  });

  it("opens the text view at the top from the first figure", () => {
    const scrolledInto: string[] = [];
    const original = Element.prototype.scrollIntoView;
    const originalScrollTo = window.scrollTo;
    const tops: number[] = [];
    Element.prototype.scrollIntoView = function (this: Element) {
      scrolledInto.push(this.getAttribute("aria-labelledby") ?? "");
    };
    window.scrollTo = ((options: ScrollToOptions) => {
      tops.push(options.top ?? -1);
    }) as typeof window.scrollTo;
    try {
      renderPage("?view=figures");
      fireEvent.click(screen.getByRole("radio", { name: "Text" }));
      expect(scrolledInto).toEqual([]);
      expect(tops).toEqual([0]);
    } finally {
      Element.prototype.scrollIntoView = original;
      window.scrollTo = originalScrollTo;
    }
  });

  it("shows a signed-out reader the first step and a way to sign in", () => {
    served.current = previewOf(chart);
    renderPage();

    expect(drawings()).toHaveLength(1);
    expect(
      screen.getByText(`Step 1 of ${steps.length}`, { exact: false }),
    ).toBeTruthy();
    expect(document.getElementById("panel-post")).toBeNull();
    expect(screen.queryByRole("heading", { name: "Notes" })).toBeNull();
    expect(screen.queryByText(chart.summary)).toBeNull();
    const notice = screen.getByRole("complementary", { name: "Preview" });
    expect(notice.textContent).toContain(
      `the other ${steps.length - 1} steps and the structure after the closing`,
    );
    const signIn = screen.getByRole("link", { name: "Sign in" });
    const path = `/agreements/${VMWARE}/transaction-structure`;
    expect(signIn.getAttribute("href")).toBe(`/login?next=${encodeURIComponent(path)}`);
  });

  it("keeps the preview to one figure in the figures view", () => {
    served.current = previewOf(chart);
    const view = "?view=figures#figure-heading";
    renderPage(view);

    expect(drawings()).toHaveLength(1);
    press("ArrowRight");
    expect(figureHeading()).toBe(steps[0].title);
    expect(screen.getByRole("complementary", { name: "Preview" })).toBeTruthy();
    const signIn = screen.getByRole("link", { name: "Sign in" });
    const path = `/agreements/${VMWARE}/transaction-structure${view}`;
    expect(signIn.getAttribute("href")).toBe(`/login?next=${encodeURIComponent(path)}`);
  });

  it("lets a wide drawing keep the arrow keys while it has focus", () => {
    const widths = vi
      .spyOn(HTMLElement.prototype, "scrollWidth", "get")
      .mockReturnValue(2000);
    const columns = vi
      .spyOn(HTMLElement.prototype, "clientWidth", "get")
      .mockReturnValue(500);
    try {
      renderPage("?view=figures");
      const region = screen.getByRole("region", {
        name: "Drawing, scrolls sideways",
      });
      expect(region.getAttribute("tabindex")).toBe("0");
      region.focus();
      press("ArrowRight", region);
      expect(figureHeading()).toBe(steps[0].title);
      press("ArrowRight");
      expect(figureHeading()).toBe(steps[1].title);
    } finally {
      widths.mockRestore();
      columns.mockRestore();
    }
  });

  it("shows the not-found page when the feature is off", () => {
    flag.enabled = false;
    try {
      renderPage();
      expect(
        screen.getByRole("heading", { name: "Page not found" }),
      ).toBeTruthy();
      expect(screen.queryAllByRole("img")).toHaveLength(0);
    } finally {
      flag.enabled = true;
    }
  });

  it("keeps the title, the legend and the key with the figure", () => {
    const { container } = renderPage("?view=figures");

    expect(
      screen.getByText(`Step 1 of ${steps.length}`, { exact: false }),
    ).toBeTruthy();
    expect(
      container.querySelectorAll("[data-legend-flow]").length,
    ).toBeGreaterThan(0);
    expect(screen.getByText("Ownership")).toBeTruthy();
  });

  it("flips with the next and previous buttons and stops at the ends", () => {
    renderPage("?view=figures");
    const previous = screen.getByRole("button", { name: "Previous figure" });
    const next = screen.getByRole("button", { name: "Next figure" });

    expect(previous.getAttribute("aria-disabled")).toBe("true");
    fireEvent.click(previous);
    expect(figureHeading()).toBe(steps[0].title);

    fireEvent.click(next);
    expect(figureHeading()).toBe(steps[1].title);
    expect(search()).toBe(`?view=figures&step=${steps[1].id}`);
    expect(previous.getAttribute("aria-disabled")).toBe("false");

    for (let i = 0; i < steps.length + 2; i += 1) fireEvent.click(next);
    expect(figureHeading()).toBe("Post-closing structure");
    expect(search()).toBe("?view=figures&step=post");
    expect(next.getAttribute("aria-disabled")).toBe("true");
  });

  it("jumps to a figure from the step control and marks it current", () => {
    renderPage("?view=figures");
    const control = screen.getByRole("navigation", { name: "Figure" });
    const buttons = control.querySelectorAll("button");
    expect(buttons).toHaveLength(steps.length + 1);

    fireEvent.click(
      screen.getByRole("button", {
        name: `Step 3: ${steps[2].title}`,
      }),
    );
    expect(figureHeading()).toBe(steps[2].title);
    expect(control.querySelector('[aria-current="step"]')?.textContent).toBe(
      "3",
    );
  });

  it("flips with the left and right arrow keys", () => {
    renderPage("?view=figures");

    press("ArrowRight");
    expect(figureHeading()).toBe(steps[1].title);
    press("ArrowRight");
    expect(figureHeading()).toBe(steps[2].title);
    press("ArrowLeft");
    expect(figureHeading()).toBe(steps[1].title);
    // A control inside the view passes the keys on.
    press("ArrowLeft", screen.getByRole("button", { name: "Next figure" }));
    expect(figureHeading()).toBe(steps[0].title);
    press("ArrowLeft");
    expect(figureHeading()).toBe(steps[0].title);
  });

  it("leaves the arrow keys to a control outside the view", () => {
    renderPage("?view=figures");

    press("ArrowRight", screen.getByRole("textbox", { name: "Elsewhere" }));
    expect(figureHeading()).toBe(steps[0].title);
  });

  it("does nothing on the arrow keys in the text view", () => {
    renderPage();

    press("ArrowRight");
    expect(search()).toBe("");
  });

  it("opens the figure named in the address", () => {
    renderPage(`?view=figures&step=${steps[2].id}`);

    expect(figureHeading()).toBe(steps[2].title);
    expect(drawings()).toHaveLength(1);
  });

  it("opens the post-closing figure from the address", () => {
    renderPage("?view=figures&step=post");

    expect(figureHeading()).toBe("Post-closing structure");
  });

  it("shows the first figure when the address names no known step", () => {
    renderPage("?view=figures&step=nothing");

    expect(figureHeading()).toBe(steps[0].title);
  });

  it("makes each structure chip a button that explains its term", () => {
    renderPage();

    expect(
      screen.getByRole("button", { name: "Two-step merger" }),
    ).toBeTruthy();
    expect(
      screen.getByRole("button", { name: "Holding company reorganization" }),
    ).toBeTruthy();
  });
});
