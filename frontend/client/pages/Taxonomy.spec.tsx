// @vitest-environment jsdom
/**
 * Pins the taxonomy page's default view mode and the wiring of the export
 * controls — both are single-expression decisions in the page body that no
 * component-level test would catch if they regressed.
 */
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import type { ClauseTypeTree } from "@/lib/clause-types";
import { DraftOwnerContext } from "@/hooks/use-draft-owner";
import { formatTaxonomyTreeText } from "@/lib/taxonomy-export";
import { buildTaxonomyEntries } from "@/lib/taxonomy-search";

const useTaxonomyMock = vi.fn();
const useTaxonomyCountsMock = vi.fn();
vi.mock("@/hooks/use-taxonomy", () => ({
  useTaxonomy: (...args: unknown[]) => useTaxonomyMock(...args),
  useTaxonomyCounts: (...args: unknown[]) => useTaxonomyCountsMock(...args),
  useTaxonomyNodeExample: () => ({
    example: {
      agreementUuid: "agr-1",
      sectionUuid: "sec-1",
      target: "Target Co",
      acquirer: "Buyer Co",
      year: "2021",
      heading: "Section 3.2 Capitalization",
      body: "<section><text>The authorized capital stock consists of shares.</text></section>",
      bodyFormat: "xml",
    },
    isLoading: false,
    error: null,
  }),
}));

import Taxonomy from "./Taxonomy";

const tree: ClauseTypeTree = {
  Corporate: {
    id: "l1-corp",
    children: {
      "Capital Structure": {
        id: "l2-cap",
        children: { "Authorized Capital": { id: "l3-auth" } },
      },
    },
  },
};

beforeAll(() => {
  window.matchMedia = ((query: string) => ({
    matches: false,
    media: query,
    onchange: null,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    addListener: () => undefined,
    removeListener: () => undefined,
    dispatchEvent: () => false,
  })) as unknown as typeof window.matchMedia;
});

afterEach(() => {
  cleanup();
  useTaxonomyMock.mockReset();
});

function renderPage(
  state: {
    taxonomyTree: ClauseTypeTree | null;
    isLoading: boolean;
    error?: string | null;
    rawError?: unknown;
    retry?: () => void;
  } = {
    taxonomyTree: tree,
    isLoading: false,
  },
  path = "/taxonomy",
  counts: Record<string, number> | null = { "l1-corp": 1500, "l2-cap": 1500, "l3-auth": 1234 },
) {
  useTaxonomyMock.mockReturnValue({ error: null, rawError: null, retry: vi.fn(), ...state });
  useTaxonomyCountsMock.mockReturnValue({ counts, isLoading: counts === null, error: null });
  return render(taxonomyPage(path, 0));
}

function taxonomyPage(path: string, owner: number) {
  return (
    <MemoryRouter initialEntries={[path]}>
      <DraftOwnerContext.Provider value={owner}>
        <Taxonomy />
      </DraftOwnerContext.Provider>
    </MemoryRouter>
  );
}

describe("Taxonomy page", () => {
  it("shows a group without types as a group, with no search that finds nothing", async () => {
    const covenants = {
      id: "ma.nav.covenants",
      children: {
        Governance: { id: "ma.nav.covenants.governance", children: { "D&O": { id: "ma.dando" } } },
        "Tax Matters": { id: "ma.nav.covenants.tax" },
      },
    };
    renderPage({ taxonomyTree: { "Other Covenants": covenants }, isLoading: false }, "/taxonomy?node=ma.nav.covenants.tax");
    expect(await screen.findByText("1 category · 2 groups · 1 type")).toBeTruthy();
    const panel = within(await screen.findByRole("dialog"));
    expect(panel.getByText("Group")).toBeTruthy();
    expect(panel.queryByRole("link", { name: "Find in search" })).toBeNull();
    const sideLinks = () => screen.queryAllByRole("link", { name: /^Find .* in search$/, hidden: true }).map((link) => link.getAttribute("aria-label"));
    await waitFor(() => expect(sideLinks()).toEqual(["Find D&O in search"]), { timeout: 4000 });
    expect(formatTaxonomyTreeText(buildTaxonomyEntries({ "Other Covenants": covenants }))).toContain("Tax Matters [ma.nav.covenants.tax] (0 types)");
  });

  it("holds a place in the Sections column while the counts load", async () => {
    const { container } = renderPage(undefined, "/taxonomy", null);
    expect(await screen.findByText("Sections")).toBeTruthy();
    await waitFor(() => expect(container.querySelectorAll(".animate-pulse")).toHaveLength(3));
  });

  it("forgets a local filter when another account takes over", () => {
    const page = renderPage();
    fireEvent.click(screen.getByRole("radio", { name: "Tile" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "private query" } });
    page.rerender(taxonomyPage("/taxonomy", 1));
    expect(screen.getByRole<HTMLInputElement>("textbox").value).toBe("");
    expect(screen.getByRole("radio", { name: "Tile" }).getAttribute("data-state")).toBe("on");
  });

  it("resolves a mixed-case taxonomy link to the published node", async () => {
    renderPage(undefined, "/taxonomy?node=L3-AUTH");
    expect(await screen.findByRole("region", { name: "Example section" })).toBeTruthy();
  });

  it.each([
    ["after it opened from the tree", "/taxonomy", "Authorized Capital"],
    ["after a direct visit", "/taxonomy?node=l3-auth", "Authorized Capital"],
    ["after a link in the sheet showed another entry", "/taxonomy", "Capital Structure"],
  ])("returns focus from the phone sheet to its entry %s", async (_when, path, last) => {
    renderPage(undefined, path);
    if (path === "/taxonomy") {
      const opener = await screen.findByRole("button", { name: "Authorized Capital" }, { timeout: 4000 });
      opener.focus();
      fireEvent.click(opener);
    }
    const sheet = await screen.findByRole("dialog");
    await waitFor(() => expect(document.querySelector('[id="taxonomy-l3-l3-auth"]')).toBeTruthy(), { timeout: 4000 });
    if (last === "Capital Structure") fireEvent.click(within(sheet).getByRole("button", { name: last }));
    fireEvent.click(within(sheet).getByRole("button", { name: "Close" }));
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("button", { name: last })));
  });

  it("opens in tree view rather than tile view", () => {
    renderPage();

    expect(
      screen.getByRole("radio", { name: "Tree" }).getAttribute("data-state"),
    ).toBe("on");
    expect(
      screen.getByRole("radio", { name: "Tile" }).getAttribute("data-state"),
    ).toBe("off");
    expect(screen.getByRole("heading", { name: "Clause types" })).toBeTruthy();
  });

  it("enables the export controls once the taxonomy has loaded", () => {
    renderPage();

    for (const name of [/copy taxonomy tree/i, /download taxonomy tree/i]) {
      expect((screen.getByRole("button", { name }) as HTMLButtonElement).disabled).toBe(
        false,
      );
    }
  });

  it("clears a pending 'Copied' flash when switching to the other taxonomy", async () => {
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText: vi.fn().mockResolvedValue(undefined) },
      configurable: true,
      writable: true,
    });

    renderPage();
    fireEvent.click(screen.getByRole("button", { name: /copy taxonomy tree/i }));
    await screen.findByText("Copied");

    // Switching tabs must not leave the previous taxonomy's success state
    // sitting over the one now being fetched.
    fireEvent.click(screen.getByRole("radio", { name: "Tax" }));
    await waitFor(() => expect(screen.queryByText("Copied")).toBeNull());
  });

  it("disables the export controls while the taxonomy is loading or empty", () => {
    renderPage({ taxonomyTree: null, isLoading: true });

    for (const name of [/copy taxonomy tree/i, /download taxonomy tree/i]) {
      expect((screen.getByRole("button", { name }) as HTMLButtonElement).disabled).toBe(
        true,
      );
    }

    cleanup();
    useTaxonomyMock.mockReset();
    renderPage({ taxonomyTree: {}, isLoading: false });

    for (const name of [/copy taxonomy tree/i, /download taxonomy tree/i]) {
      expect((screen.getByRole("button", { name }) as HTMLButtonElement).disabled).toBe(
        true,
      );
    }
  });

  it("links each type to search and shows its corpus count", async () => {
    renderPage();

    const link = await screen.findByRole("link", { name: "Find Authorized Capital in search" });
    expect(link.getAttribute("href")).toBe("/search?standard_id=l3-auth");
    expect(screen.getByLabelText("1,234 sections")).toBeTruthy();
  });

  it("shows one hierarchy of matches and lets users collapse or clear it", async () => {
    renderPage({
      taxonomyTree: {
        Corporate: {
          id: "corporate",
          children: {
            Equity: {
              id: "equity",
              children: {
                "Authorized shares": { id: "authorized" },
                "Issued shares": { id: "issued" },
                "Treasury stock": { id: "treasury" },
              },
            },
          },
        },
      },
      isLoading: false,
    });
    const query = screen.getByRole("textbox");
    fireEvent.change(query, { target: { value: "shares" } });
    expect(await screen.findByText("2 matches")).toBeTruthy();
    expect(screen.getAllByText("Corporate")).toHaveLength(1);
    expect(screen.getAllByText("Equity")).toHaveLength(1);
    expect(screen.queryByText("Treasury stock")).toBeNull();
    const link = "Find Issued shares in search";
    expect(screen.getByRole("link", { name: link }).getAttribute("href")).toBe("/search?standard_id=issued");
    fireEvent.click(screen.getByRole("button", { name: "Collapse Corporate" }));
    expect(screen.queryByRole("link", { name: link })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Clear taxonomy search" }));
    expect(document.activeElement).toBe(query);
    expect(screen.getByText("Treasury stock")).toBeTruthy();
  });

  it("reveals ID matches and keeps the filtered tree in tile view", async () => {
    renderPage();
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "l3-auth" } });
    expect(await screen.findByText("l3-auth")).toBeTruthy();
    fireEvent.click(screen.getByRole("radio", { name: "Tile" }));
    const result = screen.getByRole("button", { name: "View clause: Corporate > Capital Structure > Authorized Capital" });
    fireEvent.click(result);
    expect(screen.getByRole("dialog", { name: "Taxonomy" })).toBeTruthy();
  });
  it("names each tile heading after its title alone", async () => {
    renderPage();
    fireEvent.click(screen.getByRole("radio", { name: "Tile" }));
    expect(await screen.findByRole("heading", { level: 3, name: "Corporate" }, { timeout: 4000 })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Toggle Corporate" }));
    expect(screen.getByRole("heading", { level: 4, name: "Capital Structure" })).toBeTruthy();
  });

  it("opens the node panel with path, count and an example", async () => {
    renderPage();

    fireEvent.click(await screen.findByRole("button", { name: /Authorized Capital/ }));

    const panel = await screen.findByRole("heading", { name: "Authorized Capital", level: 2 });
    expect(panel).toBeTruthy();
    const path = screen.getByRole("navigation", { name: "Parent path" });
    expect(path.textContent).toContain("Corporate");
    expect(path.textContent).toContain("Capital Structure");
    expect(screen.getByText("1,234 sections")).toBeTruthy();
    expect(screen.getByText("The authorized capital stock consists of shares.")).toBeTruthy();
    expect(
      screen.getByRole("link", { name: "Open in agreement" }).getAttribute("href"),
    ).toBe("/agreements/agr-1?from=%2Ftaxonomy%3Fnode%3Dl3-auth&focusSectionUuid=sec-1");
  });

  it("offers Try again when the taxonomy fails to load", () => {
    const retry = vi.fn();
    renderPage({
      taxonomyTree: null,
      isLoading: false,
      error: "Unable to load the taxonomy.",
      rawError: Object.assign(new TypeError("Failed to fetch"), { status: 0 }),
      retry,
    });

    expect(screen.getByText("Couldn't reach the server")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /try again/i }));
    expect(retry).toHaveBeenCalledTimes(1);
  });

  it("leaves the phone search results in place while inspecting a node", async () => {
    renderPage();
    const query = screen.getByRole("textbox", { name: "Find a section class" });
    fireEvent.change(query, { target: { value: "authorized" } });
    const result = await screen.findByRole("button", { name: /View clause: .*Authorized Capital/ });
    const node = document.getElementById("taxonomy-l3-l3-auth")!;
    node.scrollIntoView = vi.fn();
    vi.useFakeTimers();
    try {
      fireEvent.click(result);
      expect(screen.getByRole("dialog", { name: "Taxonomy" })).toBeTruthy();
      vi.advanceTimersByTime(100);
      expect(node.scrollIntoView).not.toHaveBeenCalled();
      fireEvent.click(screen.getByRole("button", { name: "Close" }));
      expect(screen.getByDisplayValue("authorized")).toBe(query);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("a level 2 entry without children", () => {
  const shallowTree: ClauseTypeTree = {
    Covenants: {
      id: "tax.nav.interim",
      children: { "Timely Payment": { id: "tax.interim.timely_payment", children: {} } },
    },
  };

  it("wraps the displayed identifier between components and copies its exact value", async () => {
    const id = "tax.interim.timely_payment";
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
    renderPage({ taxonomyTree: shallowTree, isLoading: false });
    const row = await screen.findByRole("button", { name: /Timely Payment/ });
    expect(row.textContent).not.toContain(id);
    fireEvent.click(screen.getByRole("checkbox", { name: "Show IDs" }));
    expect(row.textContent).toContain(id);
    expect(row.querySelectorAll("wbr")).toHaveLength(3);
    fireEvent.click(row);
    const copy = await screen.findByRole("button", { name: "Copy standard ID" });
    expect(copy.closest("dd")?.textContent).toContain(id);
    fireEvent.click(copy);
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(id));
  });

  it("links to search in both views and has no empty accordion", async () => {
    renderPage({ taxonomyTree: shallowTree, isLoading: false });
    expect(screen.getByText("1 category · 0 groups · 1 type")).toBeTruthy();
    const link = await screen.findByRole(
      "link",
      { name: "Find Timely Payment in search" },
      { timeout: 4000 },
    );
    expect(link.getAttribute("href")).toContain("standard_id=tax.interim.timely_payment");

    fireEvent.click(screen.getByRole("radio", { name: "Tile" }));
    fireEvent.click(screen.getByRole("button", { name: "Toggle Covenants" }));
    expect(screen.getByRole("link", { name: "Find Timely Payment in search" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Toggle Timely Payment" })).toBeNull();
  });
});
