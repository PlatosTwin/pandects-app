// @vitest-environment jsdom
import { useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { Link, MemoryRouter, Route, Routes, useNavigate } from "react-router-dom";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from "vitest";

const starContext = vi.hoisted(() => vi.fn());
vi.mock("@/components/StarButton", () => ({
  StarButton: ({ context }: { context?: Record<string, unknown> }) => {
    starContext(context);
    return <span data-testid="star" />;
  },
}));
const submitFlag = vi.hoisted(() => vi.fn());
vi.mock("@/hooks/use-auth", () => ({ useAuth: () => ({ status: "authenticated" }) }));
vi.mock("@/hooks/use-saved-excerpts", () => ({
  useSavedExcerpts: () => ({
    data: ["first", "second"].map(id => ({
      id, agreement_uuid: "A", context: { section_uuid: "s", quote: "terms" }, note: "Private note",
    })),
  }),
}));
vi.mock("@/lib/auth-api", () => ({ flagAsInaccurate: submitFlag }));
vi.mock("@/hooks/use-toast", () => ({ useToast: () => ({ toast: vi.fn() }) }));

import { SearchResultsTable, type SearchResultsTableProps } from "@/components/search/SearchResultsTable";
import { Sheet, SheetContent, SheetTitle } from "@/components/ui/sheet";
import { SearchSidebar, type SearchSidebarProps } from "@/components/search/SearchSidebar";
import {
  TransactionResultsList,
  type TransactionResultsListProps,
} from "@/components/search/TransactionResultsList";
import { createEmptySearchFilters } from "@/lib/url-params";
import { TRANSACTION_PRICE_OPTIONS } from "@/lib/constants";
import { ValueRangeFilter, YearRangeFilter } from "./RangeFacets";
import { SearchReturn, useSearchReturn } from "./search-return";
import { ReaderBackLink } from "@/components/reader/ReaderBackLink";
import { parseAgreementOrigin } from "@/lib/agreement-links";
import { ClampedText } from "./ResultBits";
import { keywordHighlightPattern } from "./Highlight";
import type { SearchResult } from "@shared/sections";
import type { TransactionSearchResult } from "@shared/transactions";

afterEach(() => {
  cleanup();
  submitFlag.mockClear();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function wrap(children: ReactNode) {
  return render(
    <MemoryRouter>
      {children}
    </MemoryRouter>,
  );
}

describe("range resets", () => {
  function renderRanges(initial = createEmptySearchFilters()) {
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
    onTestFinished(() => { Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView"); });
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
    const change = vi.fn();
    function Filters() {
      const [filters, setFilters] = useState(initial);
      const apply = (field: string, values: string[]) => {
        change(field, values);
        setFilters((current) => ({ ...current, [field]: values }));
      };
      return <>
        <YearRangeFilter years={filters.year ?? []} onChange={(years) => apply("year", years)} />
        <ValueRangeFilter filters={filters} onChange={apply} />
      </>;
    }
    render(<Filters />);
    return change;
  }

  async function choose(control: string, choice: string | RegExp) {
    fireEvent.keyDown(screen.getByRole("combobox", { name: control }), { key: "ArrowDown" });
    fireEvent.click(await screen.findByRole("option", { name: choice }));
  }

  it.each(["from", "to"])("clears a one-sided year range when Year %s returns to Any", async (bound) => {
    const change = renderRanges();
    await choose(`Year ${bound}`, "2021");
    await choose(`Year ${bound}`, "Any");
    expect(change).toHaveBeenLastCalledWith("year", []);
  });

  it("drops an implicit minimum but keeps an explicit $0 when removing a price ceiling", async () => {
    const change = renderRanges();
    await choose("Total value to", "under $1B");
    await choose("Total value to", "Max");
    expect(change).toHaveBeenLastCalledWith("transaction_price_total", []);
    await choose("Total value from", "$0");
    await choose("Total value to", "under $1B");
    await choose("Deal value component", "Cash value");
    await choose("Cash value to", "under $1B");
    await choose("Cash value to", "Max");
    expect(change).toHaveBeenLastCalledWith("transaction_price_cash", []);
    await choose("Deal value component", /^Total deal value/);
    await choose("Total value to", "Max");
    expect(change).toHaveBeenLastCalledWith("transaction_price_total", TRANSACTION_PRICE_OPTIONS);
  });

  it("says that the chosen upper value limit is not included", () => {
    renderRanges({ transaction_price_total: ["1B - 2B", "2B - 5B"] });
    expect(screen.getByRole("combobox", { name: "Total value from" }).textContent).toBe("$1B");
    expect(screen.getByRole("combobox", { name: "Total value to" }).textContent).toBe("under $5B");
    expect(screen.getByText("to under")).toBeTruthy();
  });

  it("finds an upper value limit by its typed amount", async () => {
    renderRanges();
    const limit = screen.getByRole("combobox", { name: "Total value to" });
    fireEvent.keyDown(limit, { key: "ArrowDown" });
    await screen.findByRole("option", { name: "under $10B" });
    for (const key of "$10B") fireEvent.keyDown(document.activeElement!, { key });
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("option", { name: "under $10B" })));
  });

  it("can clear one-sided ranges after reopening filters from a link", async () => {
    const change = renderRanges({
      year: ["2000", "2001"],
      transaction_price_cash: TRANSACTION_PRICE_OPTIONS.slice(0, 3),
    });
    await choose("Year to", "Any");
    expect(change).toHaveBeenLastCalledWith("year", []);
    await choose("Cash value to", "Max");
    expect(change).toHaveBeenLastCalledWith("transaction_price_cash", []);
  });
});

describe("deal value component", () => {
  const shown = () => screen.getByRole("combobox", { name: "Deal value component" }).textContent;
  const empty = createEmptySearchFilters();
  const view = (filters: typeof empty) => <ValueRangeFilter filters={filters} onChange={vi.fn()} />;

  it("shows a filter that a link or Back sets after mount", () => {
    const { rerender } = render(view(empty));
    expect(shown()).toContain("Total deal value");
    rerender(view({ ...empty, transaction_price_cash: ["1B - 2B"] }));
    expect(shown()).toContain("Cash value");
    expect(screen.getByRole("combobox", { name: "Cash value from" }).textContent).toBe("$1B");
  });

  it("stays on the chosen component, also after its range is cleared", async () => {
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
    onTestFinished(() => { Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView"); });
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
    const choose = async (control: string, choice: string | RegExp) => {
      fireEvent.keyDown(screen.getByRole("combobox", { name: control }), { key: "ArrowDown" });
      fireEvent.click(await screen.findByRole("option", { name: choice }));
    };
    function Filters() {
      const [filters, setFilters] = useState({ ...empty, transaction_price_cash: ["1B - 2B"] });
      return <ValueRangeFilter filters={filters} onChange={(field, buckets) =>
        setFilters((current) => ({ ...current, [field]: buckets }))} />;
    }
    render(<Filters />);
    await choose("Deal value component", "Stock value");
    expect(shown()).toContain("Stock value");
    await choose("Deal value component", /^Cash value/);
    await choose("Cash value from", "Min");
    await choose("Cash value to", "Max");
    expect(shown()).toContain("Cash value");
    await choose("Deal value component", "Stock value");
    await choose("Stock value to", "under $1B");
    await choose("Deal value component", /^Cash value/);
    await choose("Cash value to", "under $1B");
    await choose("Cash value to", "Max");
    // Stock now holds the only filter.
    expect(shown()).toContain("Cash value");
  });
});

describe("SearchSidebar", () => {
  function renderRail(overrides: Partial<SearchSidebarProps> = {}) {
    const props: SearchSidebarProps = {
      mode: "sections",
      taxTree: {},
      filters: {
        ...createEmptySearchFilters(),
        year: ["2022", "2023"],
        deal_status: ["pending"],
        target_counsel: ["Firm A", "Firm B"],
      },
      target_counsels: [],
      acquirer_counsels: [],
      target_industries: [],
      acquirer_industries: [],
      isLoadingFilterOptions: false,
      onToggleFilterValue: vi.fn(),
      onPatchFilters: vi.fn(),
      onTextFilterChange: vi.fn(),
      variant: "sheet",
      ...overrides,
    };
    wrap(<SearchSidebar {...props} />);
    return props;
  }

  it("links the desktop and mobile triggers to their own filter groups", () => {
    renderRail({ variant: "rail" });
    renderRail({ variant: "sheet" });
    const panels = screen.getAllByRole("region", { name: "Search filters" });
    expect(panels).toHaveLength(2);
    for (const panel of panels) {
      const trigger = within(panel).getByRole("button", { name: "Parties" });
      fireEvent.click(trigger);
      const target = document.getElementById(trigger.getAttribute("aria-controls")!);
      expect(panel.contains(target)).toBe(true);
    }
  });

  it("distinguishes sponsor control of a target from a sponsor buying directly", () => {
    const props = renderRail();
    fireEvent.click(screen.getByRole("button", { name: "Parties" }));
    const target = screen.getByRole("group", { name: "PE-controlled target" });
    const buyer = screen.getByRole("group", { name: "PE sponsor buyer" });
    fireEvent.click(within(target).getByRole("checkbox", { name: "Yes" }));
    fireEvent.click(within(buyer).getByRole("checkbox", { name: "No" }));
    expect(props.onToggleFilterValue).toHaveBeenCalledWith("target_pe", "true");
    expect(props.onToggleFilterValue).toHaveBeenCalledWith("acquirer_pe", "false");
  });

  it("shows each group's active count and resets just that group", () => {
    const props = renderRail();
    const deal = screen.getByRole("button", { name: /^Deal 2 active$/ });
    expect(deal).toBeTruthy();
    expect(screen.getByRole("button", { name: /^Counsel 2 active$/ })).toBeTruthy();
    expect(screen.getByRole("button", { name: /^Parties$/ })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Reset Counsel filters" }));
    expect(props.onPatchFilters).toHaveBeenCalledWith({ target_counsel: [], acquirer_counsel: [] });
    expect(screen.queryByRole("button", { name: "Reset Parties filters" })).toBeNull();
  });

  it.each(["rail", "sheet"] as const)("keeps focus in the filter %s when Reset and Clear filters go away", async (variant) => {
    function Rail() {
      const [filters, setFilters] = useState({ ...createEmptySearchFilters(), deal_status: ["pending"], target_counsel: ["Firm A"] });
      return (
        <SearchSidebar
          variant={variant} mode="sections" taxTree={{}} filters={filters}
          target_counsels={[]} acquirer_counsels={[]} target_industries={[]} acquirer_industries={[]}
          isLoadingFilterOptions={false} onToggleFilterValue={vi.fn()} onTextFilterChange={vi.fn()} onCollapse={vi.fn()}
          onPatchFilters={(patch) => setFilters((prev) => ({ ...prev, ...patch }) as typeof prev)}
        />
      );
    }
    if (variant === "rail") wrap(<Rail />);
    else {
      // An open dialog takes focus on its own box when the focused control goes away.
      wrap(<Sheet open><SheetContent aria-describedby={undefined}><SheetTitle>Filters</SheetTitle><Rail /></SheetContent></Sheet>);
    }
    const steps = [["Reset Counsel filters", "Counsel"], ["Clear sidebar filters", "Collapse filters"]];
    for (const [name, next] of variant === "rail" ? steps : steps.slice(0, 1)) {
      const button = screen.getByRole("button", { name });
      button.focus();
      fireEvent.click(button);
      await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("button", { name: next })));
    }
  });

  it.each([
    ["to", "100M - 250M", "under $100M", "under $500M", ["100M - 250M", "250M - 500M"]],
    ["from", "100M - 250M", "$250M", "$0", ["0 - 100M", "100M - 250M"]],
    ["from", "20B+", null, "Min", []],
  ] as const)("changes the %s bound for %s without widening across a conflict", async (bound, bucket, conflict, choice, expected) => {
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
    onTestFinished(() => { Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView"); });
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
    const props = renderRail({
      filters: { ...createEmptySearchFilters(), transaction_price_total: [bucket] },
    });
    fireEvent.keyDown(screen.getByRole("combobox", { name: `Total value ${bound}` }), { key: "ArrowDown" });
    const option = await screen.findByRole("option", { name: choice });
    if (conflict) expect(screen.queryByRole("option", { name: conflict })).toBeNull();
    fireEvent.click(option);
    expect(props.onPatchFilters).toHaveBeenCalledWith({ transaction_price_total: expected });
  });

  it("opens groups that already hold a filter and adds the tax group in Tax mode", () => {
    renderRail({ mode: "tax" });
    expect(screen.getByRole("button", { name: /^Counsel 2 active$/ }).getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByRole("button", { name: /^Parties$/ }).getAttribute("aria-expanded")).toBe("false");
    expect(screen.getByRole("checkbox", { name: /Include reps & warranties clauses/ })).toBeTruthy();
  });

  it.each([
    ["tax.nav.reps", undefined, true, false],
    ["tax.example.leaf", undefined, true, false],
    ["tax.example.leaf", false, false, undefined],
    ["tax.transfer.allocation", undefined, false, true],
    ["tax.transfer.allocation", true, true, undefined],
  ] as const)("shows the effective inclusion for %s with override %s", (id, override, checked, nextOverride) => {
    const props = renderRail({
      mode: "tax",
      filters: { clauseType: [id], include_rep_warranty: override },
      taxTree: {
        Representations: {
          id: "tax.nav.reps",
          children: { Returns: { id: "tax.nav.returns", children: { Filing: "tax.example.leaf" } } },
        },
        Transfer: "tax.transfer.allocation",
      },
    });
    const box = screen.getByRole<HTMLInputElement>("checkbox", { name: /Include reps & warranties clauses/ });
    expect(box.checked).toBe(checked);
    fireEvent.click(box);
    expect(props.onPatchFilters).toHaveBeenCalledWith({ include_rep_warranty: nextOverride });
    if (override !== undefined) {
      fireEvent.click(screen.getByRole("button", { name: "Reset Tax clauses filters" }));
      expect(props.onPatchFilters).toHaveBeenLastCalledWith({ include_rep_warranty: undefined });
    }
  });

  it.each(["Target", "Acquirer industry", "Target counsel"])("names the %s search and connects both controls to their popups", async (label) => {
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
    renderRail();
    if (!label.includes("counsel")) fireEvent.click(screen.getByRole("button", { name: "Parties" }));
    const trigger = screen.getByRole("button", { name: label });
    fireEvent.click(trigger);
    const dialog = await screen.findByRole("dialog", { name: label });
    expect(trigger.getAttribute("aria-haspopup")).toBe("dialog");
    expect(document.getElementById(trigger.getAttribute("aria-controls")!)).toBe(dialog);
    const input = within(dialog).getByRole("combobox", { name: `Search ${label}` });
    expect(document.getElementById(input.getAttribute("aria-controls")!)).toBe(within(dialog).getByRole("listbox"));
    await waitFor(() => expect(document.activeElement).toBe(input));
  });

  it("names what each Manufacturing code holds and still filters by the code", async () => {
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
    onTestFinished(() => { Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView"); });
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
    const props = renderRail({
      target_industries: ["31", "32", "33"],
      industry_labels: { "31": "Manufacturing", "32": "Manufacturing", "33": "Manufacturing" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Parties" }));
    fireEvent.click(screen.getByRole("button", { name: "Target industry" }));
    fireEvent.click(await screen.findByRole("option", { name: "Manufacturing: wood, paper, chemicals, plastics (32)" }));
    expect(props.onToggleFilterValue).toHaveBeenCalledWith("target_industry", "32");
  });

  it("never toggles an old party when Enter arrives before new suggestions", async () => {
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
    onTestFinished(() => { Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView"); });
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
    const props = renderRail({
      filters: { ...createEmptySearchFilters(), target: ["Alpha"] },
      loadTargetOptions: async (query) => query ? ["Beta"] : ["Alpha", "Gamma"],
    });
    fireEvent.click(screen.getByRole("button", { name: "Target", description: "Alpha" }));
    expect(await screen.findByRole("option", { name: "Gamma" })).toBeTruthy();
    const input = screen.getByPlaceholderText("Search Targets...");
    fireEvent.change(input, { target: { value: "Bet" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(props.onToggleFilterValue).not.toHaveBeenCalled();
    expect(screen.queryByRole("option", { name: "Gamma" })).toBeNull();
    expect(await screen.findByRole("option", { name: "Beta" })).toBeTruthy();
    fireEvent.keyDown(input, { key: "Enter" });
    expect(props.onToggleFilterValue).toHaveBeenCalledWith("target", "Beta");
  });

  it("toggles short enum values with visible checkboxes", () => {
    const props = renderRail();
    fireEvent.click(screen.getByRole("checkbox", { name: "Complete" }));
    expect(props.onToggleFilterValue).toHaveBeenCalledWith("deal_status", "complete");
  });
});

function section(overrides: Partial<SearchResult>): SearchResult {
  return {
    id: overrides.section_uuid ?? "s",
    year: 2023,
    target: "Custom Health, Inc.",
    acquirer: "Berenson Acquisition Corp.",
    article_title: "Article VII",
    section_title: "Section 7.08 Further Action",
    standard_id: ["mae"],
    standard_id_labels: {},
    xml: "<text>(a) Upon the terms.</text>",
    section_uuid: "s",
    agreement_uuid: "A",
    verified: false,
    metadata: { transaction_price_total: 185_000_000, deal_status: "cancelled" },
    ...overrides,
  };
}

describe("SearchResultsTable (sections)", () => {
  function renderSections(results: SearchResult[], options: Partial<SearchResultsTableProps> = {}) {
    const props: SearchResultsTableProps = {
      searchResults: results,
      startPosition: 1,
      selectedResults: new Set(),
      onToggleResultSelection: vi.fn(),
      clauseTypePathByStandardId: { mae: ["Other / Unclassified", "Other / Unclassified"] },
      getAgreementHref: (r) => `/agreements/${r.agreement_uuid}?focusSectionUuid=${r.section_uuid}`,
      onOpenAgreement: vi.fn(),
      signInHref: "/account",
      ...options,
    };
    wrap(<SearchResultsTable {...props} />);
    return props;
  }

  it("links identical saved quotes to separate passages while preserving the section link", () => {
    renderSections([section({ section_uuid: "s" })], { userId: "reader" });
    fireEvent.click(screen.getByRole("button", { name: "View saved excerpts in this section (2)" }));
    const links = screen.getAllByRole("link", { name: /Open passage/ });
    expect(links.map(link => link.getAttribute("href"))).toEqual([
      "/agreements/A?focusSectionUuid=s#excerpt=first",
      "/agreements/A?focusSectionUuid=s#excerpt=second",
    ]);
  });

  it("keeps an open group open when the user becomes known", () => {
    const props: SearchResultsTableProps = {
      searchResults: Array.from({ length: 5 }, (_, i) => section({ section_uuid: `s${i}`, section_title: `Section ${i}.1 Term` })),
      startPosition: 1, selectedResults: new Set(), onToggleResultSelection: vi.fn(), clauseTypePathByStandardId: {},
      getAgreementHref: () => "/", onOpenAgreement: vi.fn(), signInHref: "/account",
    };
    const { rerender } = wrap(<SearchResultsTable {...props} />);
    fireEvent.click(screen.getByRole("button", { name: /^Show \d+ more sections/ }));
    const list = screen.getByRole("list", { name: "Section results" });
    rerender(<MemoryRouter><SearchResultsTable {...props} userId="reader" /></MemoryRouter>);
    expect(screen.getByRole("list", { name: "Section results" })).toBe(list);
    expect(screen.getByRole("button", { name: /^Hide \d+ more sections/ })).toBeTruthy();
  });

  it("stars a long section without its text, which can pass the server's context limit", () => {
    renderSections([section({ xml: `<section><text>${"x".repeat(60_000)}</text></section>` })]);
    const context = starContext.mock.lastCall?.[0] as Record<string, unknown>;
    expect(context).toHaveProperty("agreement_uuid");
    expect(context).toHaveProperty("section_title");
    expect(context).toHaveProperty("standard_id");
    expect(context).not.toHaveProperty("xml");
    expect(JSON.stringify(context).length).toBeLessThan(50_000);
  });

  it("shows the section title as the headline with deal context on one meta line", () => {
    renderSections([section({ section_uuid: "1" })]);
    expect(screen.getByRole("heading", { name: "Section 7.08 Further Action" })).toBeTruthy();
    expect(screen.getByText("§7.08")).toBeTruthy();
    expect(screen.getByText("$185M")).toBeTruthy();
    expect(screen.getByText("Cancelled")).toBeTruthy();
    const parties = screen.getByTitle("Custom Health, Inc., Acquirer: Berenson Acquisition Corp.");
    expect(within(parties).getByText(", Acquirer:")).toBeTruthy();
    // Repeated taxonomy segments appear once; no rank numbers.
    expect(screen.getByText("Other / Unclassified")).toBeTruthy();
    expect(screen.queryByText(/#1/)).toBeNull();
    expect(screen.getByText("(a) Upon the terms.")).toBeTruthy();
  });

  it("keeps article, section and unnumbered captions in one column with their original link names", () => {
    renderSections([
      section({ section_uuid: "article", section_title: "", article_title: "ARTICLE I. DEFINITIONS" }),
      section({ section_uuid: "num", agreement_uuid: "B", section_title: "Section 1.01 Certain Definitions." }),
      section({ section_uuid: "plain", agreement_uuid: "C", section_title: "Interpretation" }),
    ]);
    const results = screen.getByRole("list", { name: "Section results" });
    expect(results.classList.contains("@container/sections")).toBe(true);
    expect(within(results).getByText("Art. I")).toBeTruthy();
    expect(within(results).getByText("§1.01")).toBeTruthy();
    for (const [name, caption] of [
      ["ARTICLE I. DEFINITIONS", "DEFINITIONS"],
      ["Section 1.01 Certain Definitions.", "Certain Definitions."],
      ["Interpretation", "Interpretation"],
    ]) {
      const link = within(results).getByRole("link", { name });
      expect(link.textContent).toBe(caption);
      const column = link.closest("h3")!.parentElement!;
      expect(column.classList.contains("@2xl/sections:col-start-2")).toBe(true);
      expect(within(column).getByText("(a) Upon the terms.")).toBeTruthy();
    }
  });

  it("leads with the matching heading, keeps the first reference and retains original positions", () => {
    const props = renderSections([
      section({ section_uuid: "lead", section_title: "12.19 Parent Guarantee" }),
      section({ section_uuid: "def", section_title: "Section 1.1 Definitions" }),
      section({ section_uuid: "fee", section_title: "Section 9.5 Reverse Termination Fee" }),
    ], { highlightPattern: keywordHighlightPattern("reverse termination fee"), startPosition: 26 });
    const shortcut = screen.getByRole("link", { name: "Section 9.5 Reverse Termination Fee" });
    expect(shortcut.getAttribute("href")).toBe("/agreements/A?focusSectionUuid=fee");
    expect(screen.getByRole("heading", { name: "12.19 Parent Guarantee" })).toBeTruthy();
    fireEvent.click(shortcut);
    expect(props.onOpenAgreement).toHaveBeenCalledWith(expect.objectContaining({ id: "fee" }), 28);
    expect(screen.getAllByRole("heading").map(h => h.textContent)).toEqual(["Reverse Termination Fee", "Parent Guarantee"]);
    expect(screen.getAllByText("$185M")).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: /Show 1 more section/ }));
    expect(screen.getByRole("heading", { name: "Section 1.1 Definitions" })).toBeTruthy();
    expect(screen.queryByText("Heading match in this agreement")).toBeNull();
    expect(screen.getByRole("heading", { name: "Section 9.5 Reverse Termination Fee" })).toBeTruthy();
    fireEvent.click(screen.getByRole("checkbox", { name: /Select Section 9.5/ }));
    expect(props.onToggleResultSelection).toHaveBeenCalledWith("fee");
  });

  it("does not advertise a partial all-words match or reach into another deal", () => {
    renderSections([
      section({ section_uuid: "lead" }),
      section({ section_uuid: "other", section_title: "Section 4.1 Termination" }),
      section({ section_uuid: "fee", agreement_uuid: "B", section_title: "9.5 Reverse Termination Fee" }),
    ], { highlightPattern: keywordHighlightPattern("termination fee", "all_terms"), matchMode: "all_terms" });
    expect(screen.queryByText("Heading match in this agreement")).toBeNull();
  });

  it("keeps the synthetic ellipsis out of saved highlights at the preview boundary", () => {
    const prefix = "Opening words outside the preview. ".repeat(5);
    const { container } = render(<ClampedText text={prefix + "Buyer pays the fee."}
      pattern={keywordHighlightPattern("fee")} saved={[{ start: prefix.length - 5, end: prefix.length + 5 }]} />);
    expect(container.querySelector("span")?.textContent).toBe("Buyer");
    expect(container.textContent).toMatch(/^… Buyer pays the fee/);
  });

  it("starts at a printed ligature and preserves saved offsets after the match", () => {
    const prefix = "Oﬃce. ".repeat(40);
    const text = prefix + "Conﬁdential Inﬂuence applies.";
    const start = text.indexOf("applies");
    const { container } = render(<ClampedText text={text}
      pattern={keywordHighlightPattern("confidential influence")} saved={[{ start, end: start + 7 }]} />);
    expect(container.textContent).toMatch(/^… Conﬁdential Inﬂuence applies/);
    expect(container.querySelector("mark")?.textContent).toBe("Conﬁdential Inﬂuence");
    expect(container.querySelector("span")?.textContent).toBe("applies");
  });

  it("keeps the entire hit near the start on compact rows and restores all text on expansion", () => {
    const prefix = "Some preceding language from the agreement. ".repeat(5);
    renderSections([
      section({ xml: `<text>${prefix}Buyer shall pay the Reverse Termination Fee in cash.</text>` }),
    ], { density: "compact", highlightPattern: keywordHighlightPattern("reverse termination fee") });
    const hit = screen.getByText("Reverse Termination Fee", { selector: "mark" });
    expect(hit.parentElement?.textContent).toBe("… Buyer shall pay the Reverse Termination Fee in cash.");
    fireEvent.click(screen.getByRole("button", { name: "Show full section" }));
    expect(screen.getByText(/Some preceding language/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Show less" }));
    expect(screen.queryByText(/Some preceding language/)).toBeNull();
  });

  it("opens both groups when returning to a section inside an expanded result", () => {
    renderSections([
      section({ section_uuid: "lead" }),
      section({ section_uuid: "follow", section_title: "Section 2" }),
      section({ section_uuid: "empty", section_title: "Section 3", xml: "" }),
    ], { initialExpanded: new Set(["more:lead", "empty:lead"]) });
    expect(screen.getByRole("heading", { name: "Section 2" })).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Section 3" })).toBeTruthy();
  });

  it("folds more hits from the same deal and hides empty sections behind toggles", () => {
    renderSections([
      section({ section_uuid: "1", section_title: "Section 1" }),
      section({ section_uuid: "2", section_title: "Section 2" }),
      section({ section_uuid: "3", section_title: "Section 6.11 Intentionally Omitted", xml: "" }),
    ]);
    expect(screen.queryByRole("heading", { name: "Section 2" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /Show 1 more section/ }));
    expect(screen.getByRole("heading", { name: "Section 2" })).toBeTruthy();

    expect(screen.queryByRole("heading", { name: /Intentionally Omitted/ })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "1 empty section hidden" }));
    expect(screen.getByRole("heading", { name: /Intentionally Omitted/ })).toBeTruthy();
    expect(screen.getByText("No stored text.")).toBeTruthy();
  });

  it("selects rows with a visible checkbox and opens the reader with telemetry", () => {
    const props = renderSections([section({ section_uuid: "1" })]);
    fireEvent.click(screen.getByRole("checkbox", { name: /Select Section 7.08/ }));
    expect(props.onToggleResultSelection).toHaveBeenCalledWith("1");
    const open = screen.getByRole("link", { name: /Open Section 7.08/ });
    expect(open.getAttribute("href")).toBe("/agreements/A?focusSectionUuid=1");
    fireEvent.click(open);
    expect(props.onOpenAgreement).toHaveBeenCalledWith(expect.objectContaining({ id: "1" }), 1);
  });
});

function deal(overrides: Partial<TransactionSearchResult>): TransactionSearchResult {
  return {
    agreement_uuid: "A",
    year: 2023,
    target: "Target Co",
    acquirer: "Acquirer Co",
    filing_date: null,
    prob_filing: null,
    filing_company_name: null,
    filing_company_cik: null,
    form_type: null,
    exhibit_type: null,
    transaction_price_total: null,
    transaction_price_stock: null,
    transaction_price_cash: null,
    transaction_price_assets: null,
    transaction_price_rollover: null,
    transaction_price_buyer_owned: null,
    transaction_consideration: "cash",
    target_type: null,
    acquirer_type: null,
    target_industry: null,
    acquirer_industry: null,
    announce_date: null,
    close_date: null,
    deal_status: "complete",
    attitude: null,
    deal_type: null,
    purpose: null,
    target_pe: null,
    acquirer_pe: null,
    url: null,
    match_count: 4,
    matched_sections: [
      {
        section_uuid: "sec-1",
        article_title: "Article VIII",
        section_title: "Section 8.3 Termination Fee",
        standard_id: [],
        standard_id_labels: {},
        snippet: "...the Reverse Termination Fee shall be paid...",
        matched_terms: ["Reverse Termination Fee"],
      },
    ],
    ...overrides,
  };
}

describe("TransactionResultsList (deals table)", () => {
  function renderDeals(overrides: Partial<TransactionResultsListProps> = {}) {
    const props: TransactionResultsListProps = {
      results: [deal({})],
      getAgreementHref: (r, sectionUuid) => `/agreements/${r.agreement_uuid}${sectionUuid ? `#${sectionUuid}` : ""}`,
      showMatches: true,
      clauseTypeLabelById: {},
      selectedResults: new Set(),
      onToggleResultSelection: vi.fn(),
      onToggleSelectAll: vi.fn(),
      sortBy: "year",
      sortDirection: "desc",
      onSort: vi.fn(),
      ...overrides,
    };
    wrap(<TransactionResultsList {...props} />);
    return props;
  }

  it.each([true, false])("reports the entire agreement from Deals (phone=%s)", async (phone) => {
    vi.stubGlobal("matchMedia", () => ({ matches: phone, addEventListener() {}, removeEventListener() {} }));
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
    renderDeals({ results: [deal({ agreement_uuid: "deal-1", deal_status: "cancelled", acquirer: "Buyer Inc" })] });
    expect(screen.getByRole("checkbox", { name: "Select Target Co, Acquirer: Buyer Inc" })).toBeTruthy();
    expect(screen.getByRole("link", { name: "Open agreement: Target Co, Acquirer: Buyer Inc" })).toBeTruthy();
    if (phone) {
      expect(screen.getByRole("button", {
        name: "Show details for Target Co", description: /Acquirer: Buyer Inc.*Cancelled/,
      })).toBeTruthy();
    }
    fireEvent.click(screen.getByRole("button", { name: "Report an issue" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Incorrect metadata" }));
    fireEvent.click(screen.getByRole("button", { name: "Submit" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(submitFlag).toHaveBeenCalledExactlyOnceWith({
      source: "agreement_view", agreement_uuid: "deal-1", issue_types: ["Incorrect metadata"],
      request_follow_up: false, message: undefined,
    });
  });

  it("sorts from the column headers and reports the active sort", () => {
    const props = renderDeals();
    const yearHeader = screen.getByRole("columnheader", { name: "Year" });
    expect(yearHeader.getAttribute("aria-sort")).toBe("descending");
    expect(screen.getByRole("columnheader", { name: /Target/ }).getAttribute("aria-sort")).toBe("none");
    fireEvent.click(within(screen.getByRole("columnheader", { name: /Target/ })).getByRole("button"));
    expect(props.onSort).toHaveBeenCalledWith("target");
  });

  it("shows the active Value direction and sorts on the column button", () => {
    const props = renderDeals({ sortBy: "value", sortDirection: "asc" });
    const header = screen.getByRole("columnheader", { name: /Value/ });
    expect(header.getAttribute("aria-sort")).toBe("ascending");
    fireEvent.click(within(header).getByRole("button", { name: "Value" }));
    expect(props.onSort).toHaveBeenCalledWith("value");
  });

  it("reports control and buyer role separately in expanded deal facts", () => {
    renderDeals({ results: [deal({ target_pe: 1, acquirer_pe: 0 })] });
    fireEvent.click(screen.getByRole("button", { name: "Show details for Target Co" }));
    expect(screen.getByText("PE-controlled target").nextElementSibling?.textContent).toBe("Yes");
    expect(screen.getByText("PE sponsor buyer").nextElementSibling?.textContent).toBe("No");
  });

  it("uses an em dash for a missing value and expands a row to show why it matched", () => {
    renderDeals({ highlightPattern: keywordHighlightPattern("reverse termination fee") });
    const row = screen.getAllByRole("row")[1];
    expect(within(row).getAllByText("—").length).toBeGreaterThan(0);
    expect(screen.queryByText("Why this matched")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Show details for Target Co" }));
    expect(screen.getByText("Why this matched")).toBeTruthy();
    expect(screen.getByRole("link", { name: "Section 8.3 Termination Fee" }).getAttribute("href")).toBe(
      "/agreements/A#sec-1",
    );
    expect(screen.getByText("Reverse Termination Fee").tagName).toBe("MARK");
    expect(screen.getByText("Showing 1 of 4 matching sections.")).toBeTruthy();
  });

  it("marks every whole word that the keyword search matches, and no part of a word", () => {
    const [matched] = deal({}).matched_sections;
    renderDeals({
      highlightPattern: keywordHighlightPattern("act indemnif*", "all_terms"),
      results: [deal({
        matched_sections: [{
          ...matched,
          snippet: "This Transaction and the Act: indemnify, or give indemnification.",
          matched_terms: ["Act", "indemnify"],
        }],
      })],
    });
    fireEvent.click(screen.getByRole("button", { name: "Show details for Target Co" }));
    expect([...document.querySelectorAll("mark")].map((mark) => mark.textContent)).toEqual([
      "Act", "indemnify", "indemnification",
    ]);
  });

  it("toggles a row from a plain click on the row, but not from its links", () => {
    renderDeals();
    const row = screen.getAllByRole("row")[1];
    fireEvent.click(within(row).getByText("Target Co"));
    expect(screen.getByText("Why this matched")).toBeTruthy();
    fireEvent.click(within(row).getByRole("link", { name: /Open agreement/ }));
    expect(screen.getByText("Why this matched")).toBeTruthy();
  });

  it("hides the Matches column when no clause type or keyword is applied", () => {
    renderDeals({ showMatches: false });
    expect(screen.queryByRole("columnheader", { name: "Matches" })).toBeNull();
  });

  it("only spans displayed columns when opening deal details", () => {
    renderDeals();
    // Simulate the responsive rules without loading the stylesheet in jsdom.
    const header = screen.getAllByRole("row")[0] as HTMLTableRowElement;
    for (const cell of Array.from(header.cells)) {
      if (cell.classList.contains("hidden")) cell.style.display = "none";
    }
    fireEvent.click(screen.getByRole("button", { name: "Show details for Target Co" }));
    const details = screen.getByText("Why this matched").closest("td");
    expect(details?.colSpan).toBe(4);
  });

  it("keeps the same party cells and wrapping when a deal opens", () => {
    const target = "Alder Glass Holdings";
    const acquirer = "Northline Group";
    renderDeals({
      results: [
        deal({ target, acquirer, target_counsel: "Example Law" }),
        deal({ agreement_uuid: "B" }),
      ],
    });
    const [header, first, second] = screen.getAllByRole("row") as HTMLTableRowElement[];
    expect(second.cells.length).toBe(header.cells.length);
    const partyCells = () => [target, acquirer].map((name) =>
      within(first).getByRole("cell", { name }).outerHTML,
    );
    const closed = partyCells();
    fireEvent.click(within(first).getByRole("button", { name: `Show details for ${target}` }));
    expect(partyCells()).toEqual(closed);
    expect(screen.getByText("Why this matched").closest("td")?.colSpan).toBe(header.cells.length);
  });

  it("groups each deal fact directly under the description list, as assistive technology expects", () => {
    renderDeals();
    fireEvent.click(screen.getByRole("button", { name: "Show details for Target Co" }));
    const facts = [...screen.getByText("Acquirer industry").closest("dl")!.children];
    expect(facts.length).toBeGreaterThan(10);
    for (const fact of facts) expect([...fact.children].map((child) => child.tagName)).toEqual(["DT", "DD"]);
  });

  it("keeps phone selection and agreement actions separate from opening details", () => {
    vi.stubGlobal("matchMedia", () => ({ matches: true, addEventListener() {}, removeEventListener() {} }));
    const props = renderDeals({ results: [deal({ transaction_price_total: 2_400_000_000 })] });
    const list = screen.getByRole("list", { name: "Deals" });
    expect(within(list).getByText("$2.4B")).toBeTruthy();
    expect(within(list).getByText("Complete")).toBeTruthy();
    expect(within(list).getByText("4 matches")).toBeTruthy();
    expect(within(list).getByRole("link", { name: /Open agreement/ }).getAttribute("href")).toBe("/agreements/A#sec-1");
    fireEvent.click(screen.getByRole("checkbox", { name: "Select all deals on this page" }));
    fireEvent.click(within(list).getByRole("checkbox", { name: /Select Target Co/ }));
    expect(props.onToggleSelectAll).toHaveBeenCalledOnce();
    expect(props.onToggleResultSelection).toHaveBeenCalledWith("A");
    expect(screen.queryByText("Why this matched")).toBeNull();
    fireEvent.click(within(list).getByRole("button", { name: "Show details for Target Co" }));
    expect(within(list).getByText("Why this matched")).toBeTruthy();
    expect(within(list).getByRole("button", { name: "Hide details for Target Co" }).dataset.expandedResult).toBe("A");
  });
});

describe("returning from an agreement", () => {
  // The page remembers the last trip between tests, so each test has its own search.
  let search = "/search?mode=transactions&page=1";
  beforeEach(() => { search = search.replace(/\d+$/, (page) => String(Number(page) + 1)); });
  function Results() {
    const point = useSearchReturn();
    const navigate = useNavigate();
    return (
      <SearchReturn returnPoint={point}>
        <button onClick={() => navigate(1)}>Browser forward</button>
        {createPortal(<Link to="/agreements/A">Saved passage</Link>, document.body)}
        <TransactionResultsList
          results={[deal({})]}
          initialExpanded={point?.expanded}
          getAgreementHref={() => "/agreements/A"}
          showMatches={false}
          selectedResults={new Set()}
          onToggleResultSelection={vi.fn()}
          onToggleSelectAll={vi.fn()}
          sortBy="year"
          sortDirection="desc"
          onSort={vi.fn()}
        />
      </SearchReturn>
    );
  }

  function Reader() {
    const navigate = useNavigate();
    return (
      <>
        <button onClick={() => navigate(-1)}>Browser back</button>
        <ReaderBackLink origin={parseAgreementOrigin(search)} compact={false} />
        <Link to={search}>New search</Link>
      </>
    );
  }

  it.each(["Browser back", "Back to Search"])("keeps the place after Back, Forward, and %s", async (action) => {
    vi.stubGlobal("scrollTo", vi.fn());
    vi.stubGlobal("scrollBy", vi.fn());
    vi.spyOn(HTMLElement.prototype, "getClientRects").mockReturnValue([new DOMRect()] as unknown as DOMRectList);
    render(
      <MemoryRouter initialEntries={[search]}>
        <Routes>
          <Route path="/search" element={<Results />} />
          <Route path="/agreements/A" element={<Reader />} />
        </Routes>
      </MemoryRouter>,
    );
    fireEvent.click(screen.getByRole("button", { name: "Show details for Target Co" }));
    fireEvent.click(screen.getByRole("link", { name: "Open agreement" }));
    fireEvent.click(screen.getByText("Browser back"));
    await waitFor(() => expect(document.querySelector("[data-returned]")).toBeTruthy());
    fireEvent.click(screen.getByText("Browser forward"));
    fireEvent.click(screen.getByText(action));
    await waitFor(() => expect(document.querySelector("[data-returned]")).toBeTruthy());
    expect(document.activeElement).toBe(screen.getByRole("link", { name: "Open agreement" }));
  });

  it.each(["Browser back", "Back to Search", "New search", "Saved passage"])("handles %s", async (action) => {
    vi.stubGlobal("scrollTo", vi.fn());
    const scrollBy = vi.fn();
    vi.stubGlobal("scrollBy", scrollBy);
    vi.spyOn(HTMLElement.prototype, "getClientRects").mockReturnValue([new DOMRect()] as unknown as DOMRectList);
    render(
      <MemoryRouter initialEntries={[search]}>
        <Routes>
          <Route path="/search" element={<Results />} />
          <Route path="/agreements/A" element={<Reader />} />
        </Routes>
      </MemoryRouter>,
    );
    fireEvent.click(screen.getByRole("button", { name: "Show details for Target Co" }));
    const portal = action === "Saved passage";
    const linkName = portal ? /Open agreement: Target Co/ : "Open agreement";
    const link = screen.getByRole("link", { name: linkName });
    vi.spyOn(link, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 240));
    fireEvent.click(portal ? screen.getByText(action) : link);
    fireEvent.click(await screen.findByText(portal ? "Browser back" : action));
    if (action === "New search") {
      expect(await screen.findByRole("button", { name: "Show details for Target Co" })).toBeTruthy();
      expect(scrollBy).not.toHaveBeenCalled();
    } else {
      const restored = await screen.findByRole("link", { name: linkName });
      await waitFor(() => expect(document.activeElement).toBe(restored));
      expect(restored.closest("[data-returned]")).toBeTruthy();
      expect(document.querySelectorAll("[data-returned]")).toHaveLength(1);
      expect(scrollBy).toHaveBeenCalledWith({ top: -240, behavior: "instant" });
    }
  });
});
