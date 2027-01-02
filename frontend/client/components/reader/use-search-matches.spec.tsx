// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { authFetch } from "@/lib/auth-fetch";
import { keys } from "@/lib/query-keys";
import { AgreementReader } from "../AgreementReader";
import { useSearchMatches } from "./use-search-matches";

const row = {
  section_uuid: "defs", article_title: "Defined Terms", section_title: "",
  article_order: null, section_order: null, standard_id: [],
};
const fragment = '<text>Defined Terms</text><definition><text>"Buyer" means Acme.</text></definition>';
const detail = { ...row, agreement_uuid: "a", xml: fragment };
const agreement = {
  target: "Target", acquirer: "Acme",
  xml: '<document><body><text>Recitals</text>' +
    fragment.replaceAll('"', "&quot;").replace("</definition>", "<text>Opening</text></definition>") +
    '<article uuid="art" title="Article I"><text>Buyer pays.</text>' +
    '<section uuid="s1" title="Section 1.1"><text>Buyer agrees.</text></section></article></body></document>',
};
const matches = vi.hoisted(() => ({ sectionUuids: [] as string[] }));
const index = vi.hoisted(() => ({ rows: [] as unknown[] }));
// It has its own spec, and would add a request here.
vi.mock("@/components/reader/AboutAgreement", () => ({ AboutAgreement: () => null }));
vi.mock("@/lib/auth-fetch", () => ({ authFetch: vi.fn() }));
vi.mock("@/hooks/use-agreement", () => ({
  useAgreementQuery: () => ({ agreement }),
  useAgreementSections: () => ({ sections: index.rows }),
  useReaderIndex: () => null,
}));
vi.mock("./use-reader-data", () => ({ useReaderMatches: () => ({ data: matches }) }));
vi.mock("@/hooks/use-taxonomy", () => ({ useTaxonomy: () => ({ taxonomyTree: null }) }));
vi.mock("@/hooks/use-auth", () => ({ useAuth: () => ({ user: null }) }));
vi.mock("@/hooks/use-transaction-chart", () => ({ useTransactionChart: () => ({}) }));
vi.mock("@/contexts/FavoritesContext", () => ({ useFavorites: () => ({ isStarred: () => false }) }));
vi.mock("@/components/StarButton", () => ({ StarButton: () => null }));
vi.mock("@/components/FlagAsInaccurateButton", () => ({ FlagAsInaccurateButton: () => null }));

beforeEach(() => {
  matches.sectionUuids = [];
  index.rows = [row];
  vi.mocked(authFetch).mockReset().mockResolvedValue(Response.json(detail));
  vi.stubGlobal("scrollTo", vi.fn());
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
    return new DOMRect(0, this.dataset.sectionUuid === "defs" ? 600 : 0, 100, 48);
  });
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function openReader(focus: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const view = render(
    <MemoryRouter>
      <QueryClientProvider client={client}>
        <AgreementReader agreementUuid="a" focusSectionUuid={focus} backTo="/search?q=Buyer" />
      </QueryClientProvider>
    </MemoryRouter>,
  );
  return { ...view, client };
}

it("decodes the entities in a section title", () => {
  const client = new QueryClient();
  const { result } = renderHook(
    () => useSearchMatches('<section uuid="s" title="12. Governing Law &amp; Venue">', undefined, null, null, "a", []),
    { wrapper: ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider> },
  );
  expect(result.current.docSections.get("s")?.title).toBe("12. Governing Law & Venue");
});

it("jumps to definitions despite escaped quotes and keeps the original body anchors", async () => {
  const { container } = openReader("defs");
  await waitFor(() => expect(window.scrollTo).toHaveBeenCalledWith(expect.objectContaining({ top: 460 })));
  const block = container.querySelector('[data-section-uuid="defs"]');
  expect(block?.getAttribute("data-matched")).toBe("current");
  expect(block?.querySelector('[data-anchor="body/2"] mark')?.textContent).toBe("Buyer");
  expect(container.querySelector('[data-anchor="body/3"]')?.textContent).toBe("Opening");
  expect(block?.textContent).not.toContain("Recitals");
  expect(block?.textContent).not.toContain("Opening");
  expect(screen.getByTitle("Defined Terms")).toBeTruthy();
});

it("steps to definitions before Article I and highlights article text separately from its sections", async () => {
  matches.sectionUuids = ["art", "defs", "unknown"];
  const { container } = openReader("art");
  const previous = await screen.findByLabelText("Previous matched section");
  expect(container.querySelectorAll('[data-section-uuid="art"] mark')).toHaveLength(1);
  fireEvent.click(previous);
  expect(container.querySelector('[data-section-uuid="defs"]')?.getAttribute("data-matched")).toBe("current");
  expect(screen.getByText(/1 of 2/)).toBeTruthy();
  expect(authFetch).toHaveBeenCalledTimes(1);
});

it("does not fetch details for real headings or unrelated IDs", async () => {
  matches.sectionUuids = ["s1", "missing"];
  const { container } = openReader("art");
  await screen.findByLabelText("Previous matched section");
  expect(container.querySelectorAll("[data-matched]")).toHaveLength(2);
  expect(authFetch).not.toHaveBeenCalled();
});

it.each(["defs", "missing"])("clears a pending jump for a failed or stale focus %s", async focus => {
  matches.sectionUuids = ["s1"];
  vi.mocked(authFetch).mockResolvedValue(new Response(null, { status: 404 }));
  const { container, client } = openReader(focus);
  if (focus === "defs") {
    await waitFor(() => expect(client.getQueryState(keys.sections.detail("defs"))?.status).toBe("error"));
  } else {
    expect(authFetch).not.toHaveBeenCalled();
  }
  const strip = await screen.findByLabelText("Search matches in this agreement");
  await waitFor(() => expect(strip.querySelector("[aria-live]")?.getAttribute("aria-busy")).toBe("false"));
  expect(container.querySelector('[data-section-uuid="defs"]')).toBeNull();
  expect(window.scrollTo).not.toHaveBeenCalled();
});

it.each([{ agreement_uuid: "b" }, { section_uuid: "other" }, { xml: "<text>Stale</text>" }])(
  "rejects mismatched definitions %j", async change => {
    vi.mocked(authFetch).mockResolvedValue(Response.json({ ...detail, ...change }));
    const { container, client } = openReader("defs");
    await waitFor(() => expect(client.getQueryState(keys.sections.detail("defs"))?.status).toBe("success"));
    expect(authFetch).toHaveBeenCalledTimes(1);
    expect(container.querySelector('[data-section-uuid="defs"]')).toBeNull();
    expect(container.querySelector("[data-matched]")).toBeNull();
    expect(screen.queryByLabelText("Search matches in this agreement")).toBeNull();
  },
);

describe("the section-type filter in Contents", () => {
  beforeEach(() => {
    const labels = { mae: "MAE Definition", fees: "Fees" };
    index.rows = [
      { ...row, standard_id: ["mae"], standard_id_labels: labels },
      { ...row, section_uuid: "s1", section_order: 1, article_order: 1, standard_id: ["fees"], standard_id_labels: labels },
    ];
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query.includes("min-width"), addEventListener: vi.fn(), removeEventListener: vi.fn(),
    }));
  });

  it("lists labeled definitions that have no heading, and goes to them", async () => {
    openReader("");
    fireEvent.click(await screen.findByRole("button", { name: /^MAE Definition/ }));
    expect(screen.queryByText("No sections of this type.")).toBeNull();
    expect(screen.queryByRole("button", { name: "Go to section: Section 1.1" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Go to section: Defined Terms" }));
    expect(window.scrollTo).toHaveBeenLastCalledWith(expect.objectContaining({ top: 460 }));
  });

  it("offers no type for a section it cannot find in the document", async () => {
    vi.mocked(authFetch).mockResolvedValue(new Response(null, { status: 404 }));
    const { client } = openReader("");
    expect(await screen.findByRole("button", { name: /^Fees/ })).toBeTruthy();
    await waitFor(() => expect(client.getQueryState(keys.sections.detail("defs"))?.status).toBe("error"));
    expect(screen.queryByRole("button", { name: /^MAE Definition/ })).toBeNull();
  });
});
