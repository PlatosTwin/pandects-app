// @vitest-environment jsdom
/**
 * Behavior of the reader as a whole: deep links, cross-references and Back,
 * match stepping, and the find shortcut. The data hooks are mocked; the
 * document, overlay and history run for real.
 */
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react";
import { onlineManager, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useEffect, type ReactElement } from "react";
import {
  BrowserRouter,
  MemoryRouter,
  Navigate,
  Route,
  Routes,
  useLocation,
  type InitialEntry,
  type Location,
} from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AgreementReader } from "./AgreementReader";
import { Toaster } from "./ui/toaster";
import { useToast } from "@/hooks/use-toast";
import { useReaderHistory } from "./reader/use-reader-history";
import { ApiError } from "@/lib/api/client";
import type { FavoriteCreateInput } from "@/lib/favorites-api";
import { keys } from "@/lib/query-keys";
import type { ReaderIndex } from "@/lib/reader-index";

const mocks = vi.hoisted(() => ({
  user: null as { id: string } | null,
  noteDrafts: { items: new Map(), listeners: new Set(), paused: false },
  upsertFavorite: vi.fn(),
  patchFavorite: vi.fn(),
  deleteFavorite: vi.fn(),
  listFavorites: vi.fn(),
  matches: undefined as undefined | { sectionUuids: string[]; hasMore?: boolean },
  matchStatus: "idle" as "idle" | "loading" | "error",
  refetchMatches: vi.fn(),
  redacted: false,
  withToc: false,
  backMatter: false,
  sections: [] as object[],
  loading: false,
  served: null as string | null,
  fetchNextPage: vi.fn(),
  isFetchingNextPage: false,
  useReaderIndex: vi.fn(),
}));

const XML = [
  "<document><frontMatter><text>NOW, THEREFORE,  in consideration of the parties</text></frontMatter><body>",
  '<article uuid="a1" title="ARTICLE I DEFINITIONS">',
  '<section uuid="s1" title="Section 1.1 Definitions"><text>As used in Section 5.2, terms have meanings.</text></section>',
  "</article>",
  '<article uuid="a5" title="ARTICLE V COVENANTS">',
  '<section uuid="s52" title="Section 5.2 Conduct"><text>Section 5.2 Conduct.</text><text>(c) The Company shall not act.</text></section>',
  '<section uuid="s53" title="Section 5.3 Access"><text>Access text.</text><text>Notice to Buyer. Notice to Seller.</text><text>the the the the the the the the the</text></section>',
  "</article>",
  "</body></document>",
].join("");

const AGREEMENT = {
  xml: XML,
  target: "Acme Corp",
  acquirer: "Buyer Inc",
  year: 2020,
  url: null,
  filing_date: null,
  announce_date: null,
  close_date: null,
  deal_type: null,
  deal_status: "cancelled",
  attitude: null,
  purpose: null,
  transaction_consideration: null,
  transaction_price_total: null,
  target_industry: null,
  target_industry_label: null,
  acquirer_industry: null,
  acquirer_industry_label: null,
  target_pe: null,
  acquirer_pe: null,
  is_redacted: false,
};

const INDEX: ReaderIndex = {
  schema: 1,
  enricher: "test",
  agreement_uuid: "A",
  xml_version: 1,
  stats: {},
  terms: [{ id: 1, term: "Company", decls: [], confidence: "high" }],
  uses: { "s52/1": [[8, 15, 1]] },
  outline: [
    {
      id: "a1",
      kind: "article",
      label: "I",
      title: "ARTICLE I DEFINITIONS",
      anchor: { s: "a1" },
      children: [
        { id: "s1.1", kind: "section", label: "1.1", title: "Section 1.1 Definitions", anchor: { s: "s1" } },
      ],
    },
    {
      id: "a5",
      kind: "article",
      label: "V",
      title: "ARTICLE V COVENANTS",
      anchor: { s: "a5" },
      children: [
        {
          id: "s5.2",
          kind: "section",
          label: "5.2",
          title: "Section 5.2 Conduct",
          anchor: { s: "s52" },
          children: [
            {
              id: "s5.2(c)",
              kind: "sub",
              label: "5.2(c)",
              title: "(c) The Company shall not act.",
              anchor: { s: "s52", t: 1 },
            },
          ],
        },
        { id: "s5.3", kind: "section", label: "5.3", title: "Section 5.3 Access", anchor: { s: "s53" } },
      ],
    },
  ],
  xrefs: [
    { at: { s: "s1", t: 0 }, span: [11, 22], text: "Section 5.2", status: "resolved", target: "s5.2(c)" },
  ],
};

const WITH_TOC = {
  ...AGREEMENT,
  xml: XML.replace(
    "<body>",
    "<tableOfContents><text>ARTICLE V COVENANTS        4</text><text>5.2   Conduct        5</text></tableOfContents><body>",
  ),
};

const WITH_BACK_MATTER = {
  ...AGREEMENT,
  xml: XML.replace("</body>", "</body><backMatter><text>EXHIBIT A   under Section 5.3 of the Agreement</text></backMatter>"),
};

vi.mock("@/hooks/use-agreement", () => ({
  useAgreementQuery: () => ({
    agreement: mocks.loading ? null : mocks.withToc ? WITH_TOC : mocks.backMatter ? WITH_BACK_MATTER : mocks.redacted ? { ...AGREEMENT, is_redacted: true } : AGREEMENT,
    isLoading: mocks.loading,
    error: null,
    query: { error: null, refetch: () => Promise.resolve() },
  }),
  useAgreementSections: () => ({ sections: mocks.sections, error: null }),
  useReaderIndex: (...args: unknown[]) => mocks.useReaderIndex(...args),
}));
vi.mock("@/components/reader/use-reader-data", () => ({
  useReaderMatches: () => ({
    data: mocks.matches,
    isLoading: mocks.matchStatus === "loading",
    isLoadingError: mocks.matchStatus === "error",
    refetch: mocks.refetchMatches,
    hasNextPage: mocks.matches?.hasMore,
    fetchNextPage: mocks.fetchNextPage,
    isFetchingNextPage: mocks.isFetchingNextPage,
  }),
}));
vi.mock("@/lib/served-page", () => ({
  servedPage: () => mocks.served && { path: "/agreements/A", html: mocks.served, about: "" },
}));
vi.mock("@/hooks/use-taxonomy", () => ({ useTaxonomy: () => ({ taxonomyTree: null }) }));
vi.mock("@/hooks/use-auth", () => ({ useAuth: () => ({ user: mocks.user }) }));
vi.mock("@/lib/favorites-api", async (original) => ({
  ...(await original<typeof import("@/lib/favorites-api")>()),
  listFavorites: mocks.listFavorites,
  patchFavorite: mocks.patchFavorite,
}));
vi.mock("@/hooks/use-transaction-chart", () => ({ useTransactionChart: () => ({ data: undefined }) }));
vi.mock("@/contexts/FavoritesContext", () => ({
  useFavorites: () => ({
    ensureLoaded: () => {}, isStarred: () => false,
    noteDrafts: mocks.noteDrafts,
    upsertFavorite: mocks.upsertFavorite, deleteFavorite: mocks.deleteFavorite,
  }),
}));
vi.mock("@/components/StarButton", () => ({ StarButton: () => null }));
vi.mock("@/components/FlagAsInaccurateButton", () => ({ FlagAsInaccurateButton: () => null }));

/** Viewport tops of rendered targets, keyed by section uuid or text anchor. */
const TOPS: Record<string, number> = { a1: 200, s1: 220, a5: 900, s52: 920, "s52/1": 980, s53: 1500 };
/** Site nav (64) + reader header (48) + the 28px landing gap. */
const LANDING_OFFSET = 64 + 48 + 28;

const seen: { location?: Location } = {};
function LocationProbe() {
  const current = useLocation();
  useEffect(() => {
    seen.location = current;
  });
  return null;
}

function renderReader(entry: InitialEntry, focusSectionUuid?: string, backTo?: string, agreementUuid = "A") {
  const client = new QueryClient();
  const ui = (focus?: string): ReactElement => (
    <MemoryRouter initialEntries={[entry]}>
      <LocationProbe />
      <QueryClientProvider client={client}>
        <AgreementReader agreementUuid={agreementUuid} focusSectionUuid={focus} backTo={backTo} />
      </QueryClientProvider>
    </MemoryRouter>
  );
  const result = render(ui(focusSectionUuid));
  return { ...result, client, rerenderWithFocus: (focus?: string) => result.rerender(ui(focus)) };
}

let scrollTo: ReturnType<typeof vi.fn>;

function scrollTops(): number[] {
  return scrollTo.mock.calls.map((call) => (call[0] as ScrollToOptions).top ?? -1);
}

async function documentRendered() {
  await screen.findByText("Access text.");
}

beforeEach(() => {
  mocks.user = null;
  mocks.noteDrafts.items.clear();
  mocks.noteDrafts.paused = false;
  mocks.upsertFavorite.mockReset();
  mocks.patchFavorite.mockReset();
  mocks.deleteFavorite.mockReset();
  mocks.listFavorites.mockReset().mockResolvedValue([]);
  mocks.matches = undefined;
  mocks.matchStatus = "idle";
  mocks.refetchMatches.mockReset();
  mocks.redacted = false;
  mocks.withToc = false;
  mocks.backMatter = false;
  mocks.sections = [];
  mocks.loading = false;
  mocks.served = null;
  mocks.fetchNextPage.mockReset();
  mocks.isFetchingNextPage = false;
  mocks.useReaderIndex.mockReset().mockReturnValue(INDEX);
  scrollTo = vi.fn();
  window.scrollTo = scrollTo as unknown as typeof window.scrollTo;
  Object.defineProperty(window, "scrollY", { value: 0, configurable: true, writable: true });
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (
    this: HTMLElement,
  ) {
    const height = this.tagName === "HEADER" ? 48 : 10;
    const key = this.getAttribute("data-section-uuid") ?? this.getAttribute("data-anchor") ?? "";
    const top = this.classList.contains("search-hit") ? 2200 : (TOPS[key] ?? 0);
    return { top, height, bottom: top + height, left: 0, right: 0, width: 0, x: 0, y: top, toJSON() {} };
  });
});

afterEach(() => {
  window.getSelection()?.removeAllRanges();
  cleanup();
  localStorage.clear();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function selectReaderText(text = "Access text.") {
  const range = document.createRange();
  range.selectNodeContents(within(document.querySelector<HTMLElement>(".agreement-reader-content")!).getByText(text));
  const lines = [new DOMRect(450, 220, 320, 20), new DOMRect(40, 245, 210, 20)];
  range.getClientRects = () => Object.assign(lines, { item: (i: number) => lines[i] ?? null });
  window.getSelection()?.removeAllRanges();
  window.getSelection()?.addRange(range);
  fireEvent(document, new Event("selectionchange"));
}

function mockHighlights() {
  const highlights = new Map<string, Range[]>();
  vi.stubGlobal("CSS", Object.assign(Object.create(CSS), { highlights }));
  vi.stubGlobal("Highlight", class extends Array<Range> {});
  return highlights;
}

function savedExcerpt(input: FavoriteCreateInput) {
  return {
    ...input, id: "fav", project_id: "p", project_ids: ["p"], tags: [], created: true,
    agreement_uuid: null, created_at: null, updated_at: null,
  };
}

function storeNewExcerpts() {
  mocks.upsertFavorite.mockImplementation(async input => {
    mocks.listFavorites.mockResolvedValue([{ ...input, id: "fav", agreement_uuid: "A" }]);
    return savedExcerpt(input);
  });
}

function measureSavedLine() {
  vi.spyOn(document, "createRange").mockImplementation(() => {
    const range = new Range();
    range.getClientRects = () => Object.assign([new DOMRect(40 + 10 * range.startOffset, 1700, 30, 24)], { item: () => null });
    return range;
  });
}

describe("AgreementReader heading", () => {
  it("names the business that was sold in brackets, as the served page does", () => {
    const { target } = AGREEMENT;
    AGREEMENT.target = "West Corp. /Call Center Business/";
    try {
      renderReader("/agreements/A");
      expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("West Corp. (Call Center Business)");
    } finally {
      AGREEMENT.target = target;
    }
  });
});

describe("AgreementReader excerpts", () => {
  it.each([false, true])("restores a caption through the first paragraph across match changes (initial focus=%s)", async focused => {
    mocks.user = { id: "reader" };
    const highlights = mockHighlights();
    measureSavedLine();
    storeNewExcerpts();
    const first = renderReader("/agreements/A", focused ? "s53" : undefined);
    await documentRendered();
    const section = document.querySelector<HTMLElement>('[data-section-uuid="s53"]')!;
    const caption = section.querySelector("h3")!.lastChild!.firstChild!;
    const paragraph = section.querySelector('[data-anchor="s53/0"] span')!.firstChild!;
    if (focused) {
      expect(within(section).getByText("Current match")).toBeTruthy();
      section.querySelector('[data-section-actions] [role="status"]')!.textContent = "Link copied";
    }
    fireEvent.pointerDown(section, { button: 0 });
    const selection = window.getSelection()!;
    if (focused) selection.setBaseAndExtent(paragraph, 6, caption, 0);
    else selection.setBaseAndExtent(caption, 0, paragraph, 6);
    fireEvent.pointerUp(section, { clientX: 200, clientY: 300 });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    fireEvent.click(screen.getByRole("button", { name: "Save excerpt" }));
    await screen.findByRole("button", { name: "Saved excerpts (1)" });
    expect(mocks.upsertFavorite.mock.calls[0][0].context.quote).toBe("Access\nAccess");
    first.unmount();

    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query.includes("max-width"), addEventListener: vi.fn(), removeEventListener: vi.fn(),
    }));
    const reopened = renderReader({ pathname: "/agreements/A", state: { readerExcerpt: "fav" } }, focused ? undefined : "s53");
    const checkRange = (name: string) => {
      const mark = highlights.get(name)?.[0];
      expect(mark?.startContainer.parentElement?.closest("h3")).toBeTruthy();
      expect(mark?.endContainer.parentElement?.closest('[data-anchor="s53/0"]')).toBeTruthy();
      expect(mark?.endOffset).toBe(6);
    };
    await waitFor(() => checkRange("reader-excerpt"));
    checkRange("reader-saved");
    mocks.matches = { sectionUuids: ["s53", "s52"] };
    reopened.rerenderWithFocus("s52");
    await within(document.querySelector<HTMLElement>('[data-section-uuid="s53"]')!).findByText("Matched");
    await waitFor(() => checkRange("reader-saved"));
  });

  it("does not restore an old heading word inside the current match announcement", async () => {
    mocks.user = { id: "reader" };
    const highlights = mockHighlights();
    const start = { kind: "section", key: "s53", offset: "§5.3Access".length };
    mocks.listFavorites.mockResolvedValue([{
      id: "old", agreement_uuid: "A", context: {
        section_uuid: "s53", quote: "Current",
        location: { region: "body", start, end: { ...start, offset: start.offset + "Current".length } },
      },
    }]);
    renderReader("/agreements/A", "s53");
    await screen.findByRole("button", { name: "Saved excerpts (1)" });
    const section = document.querySelector<HTMLElement>('[data-section-uuid="s53"]')!;
    expect(within(section).getByText("Current match")).toBeTruthy();
    expect(highlights.has("reader-saved")).toBe(false);
  });

  it("keeps a saved heading word when Find closes and the agreement reopens", async () => {
    mocks.user = { id: "reader" };
    const highlights = mockHighlights();
    measureSavedLine();
    storeNewExcerpts();
    const first = renderReader("/agreements/A");
    await documentRendered();
    fireEvent.keyDown(window, { key: "f", ctrlKey: true });
    const input = await screen.findByRole("searchbox", { name: "Find in agreement" });
    fireEvent.change(input, { target: { value: "Access" } });
    await screen.findByText("1 of 2");
    const hit = document.querySelector("h3 mark[data-find-hit]")!;
    const range = document.createRange();
    range.selectNodeContents(hit);
    fireEvent.pointerDown(hit, { button: 0 });
    window.getSelection()!.removeAllRanges();
    window.getSelection()!.addRange(range);
    fireEvent.pointerUp(hit, { clientX: 200, clientY: 300 });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    fireEvent.click(screen.getByRole("button", { name: "Save excerpt" }));
    await waitFor(() => expect(mocks.upsertFavorite).toHaveBeenCalledOnce());
    fireEvent.click(await screen.findByRole("button", { name: "Close find" }));
    const checkHeading = () => {
      const mark = highlights.get("reader-saved")?.[0];
      expect(mark?.toString()).toBe("Access");
      expect(mark?.startContainer.parentElement?.closest("h3")).toBeTruthy();
    };
    await waitFor(checkHeading);
    first.unmount();
    renderReader("/agreements/A");
    await waitFor(checkHeading);
  });

  it("keeps terms after Find closes, to edit or remove one at a time", async () => {
    renderReader("/agreements/A");
    await documentRendered();
    const field = { name: "Find in agreement" };
    const marks = (text: string) =>
      Array.from(document.querySelectorAll("mark[data-find-hit]")).filter(mark => mark.textContent === text);
    fireEvent.keyDown(window, { key: "f", ctrlKey: true });
    fireEvent.change(await screen.findByRole("searchbox", field), { target: { value: "Notice" } });
    await screen.findByText("1 of 2");
    fireEvent.click(screen.getByRole("button", { name: "Add term" }));
    fireEvent.change(screen.getByRole("searchbox", field), { target: { value: "Access" } });
    await screen.findByText("1 of 2");
    // An unfinished third term goes when the panel closes.
    fireEvent.click(screen.getByRole("button", { name: "Add term" }));
    expect(screen.queryByRole("list", { name: "Highlighted terms" })).toBeNull();
    fireEvent.keyDown(screen.getByRole("searchbox", field), { key: "Escape" });

    const kept = screen.getByRole("list", { name: "Highlighted terms" });
    expect(within(kept).getAllByRole("listitem").map(item => item.textContent)).toEqual(["Notice", "Access"]);
    expect(screen.queryByRole("searchbox")).toBeNull();
    expect(marks("Notice")).toHaveLength(2);
    expect(marks("Access")).toHaveLength(2);
    expect(document.querySelector("[data-find-current]")).toBeNull();

    fireEvent.click(within(kept).getByRole("button", { name: "Edit Notice" }));
    const input = screen.getByRole<HTMLInputElement>("searchbox", field);
    expect(input.value).toBe("Notice");
    await screen.findByText("1 of 2");
    fireEvent.change(input, { target: { value: "Buyer" } });
    // Close before the pause in typing: the edit still counts.
    fireEvent.click(screen.getByRole("button", { name: "Close find" }));
    expect(screen.getByRole("button", { name: "Edit Buyer" })).toBeTruthy();
    await waitFor(() => expect(marks("Buyer")).toHaveLength(1));
    expect(marks("Notice")).toHaveLength(0);

    fireEvent.click(screen.getByRole("button", { name: "Remove Buyer" }));
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("button", { name: "Remove Access" })));
    fireEvent.click(screen.getByRole("button", { name: "Remove Access" }));
    await waitFor(() => expect(document.activeElement?.textContent).toContain("Find"));
    expect(document.querySelector("mark[data-find-hit]")).toBeNull();
    expect(screen.queryByRole("list", { name: "Highlighted terms" })).toBeNull();
  });

  it.each(["at once", "after a new color", "after closing again"])("leaves the page in place when a kept term is opened, until a step %s", async (when) => {
    renderReader("/agreements/A");
    await documentRendered();
    const field = { name: "Find in agreement" };
    fireEvent.keyDown(window, { key: "f", ctrlKey: true });
    fireEvent.change(await screen.findByRole("searchbox", field), { target: { value: "the" } });
    await screen.findByText(/^1 of \d+$/);
    fireEvent.click(screen.getByRole("button", { name: "Add term" }));
    fireEvent.change(screen.getByRole("searchbox", field), { target: { value: "Access" } });
    await screen.findByText("1 of 2");
    fireEvent.click(screen.getByRole("button", { name: "Close find" }));
    scrollTo.mockClear();
    // Every match is out of view from here on.
    const rect = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect")
      .mockReturnValue(new DOMRect(0, 5000, 10, 10));
    fireEvent.click(screen.getByRole("button", { name: "Edit the" }));
    await screen.findByText(/^1 of \d+$/);
    if (when === "after a new color") {
      fireEvent.keyDown(screen.getByRole("button", { name: /^Highlight color/ }), { key: "ArrowDown" });
      fireEvent.click(await screen.findByRole("menuitemradio", { name: "Violet" }));
    } else if (when === "after closing again") {
      fireEvent.keyDown(screen.getByRole("searchbox", field), { key: "Escape" });
      fireEvent.keyDown(window, { key: "f", ctrlKey: true });
    }
    await screen.findByText(/^1 of \d+$/);
    expect(scrollTo).not.toHaveBeenCalled();
    const step = () => fireEvent.keyDown(screen.getByRole("searchbox", field), { key: "Enter" });
    step();
    expect(scrollTo).toHaveBeenCalledOnce();
    expect(screen.getByText(/^1 of \d+$/)).toBeTruthy();
    step();
    expect(screen.getByText(/^2 of \d+$/)).toBeTruthy();
    rect.mockRestore();
  });

  it("restores links and folding under kept terms, and keeps the place for the next open", async () => {
    renderReader("/agreements/A");
    await documentRendered();
    const field = { name: "Find in agreement" };
    const links = () => document.querySelectorAll(".agreement-reader-content a.reader-xref").length;
    const before = links();
    expect(before).toBeGreaterThan(0);
    const toggles = () => screen.getAllByRole<HTMLButtonElement>("button", { name: /^(Collapse|Expand) section$/ });
    fireEvent.click(toggles().at(-1)!);
    fireEvent.keyDown(window, { key: "f", ctrlKey: true });
    const input = await screen.findByRole("searchbox", field);
    fireEvent.change(input, { target: { value: "in Section" } });
    await screen.findByText("1 of 1");
    expect(links()).toBeLessThan(before);
    fireEvent.change(input, { target: { value: "the" } });
    await screen.findByText(/^1 of \d+$/);
    fireEvent.keyDown(input, { key: "Enter", shiftKey: true });
    const place = document.getElementById("reader-find-status")!.textContent;
    fireEvent.change(input, { target: { value: "the" } });
    fireEvent.click(screen.getByRole("button", { name: "Close find" }));
    expect(toggles().at(-1)!.getAttribute("aria-expanded")).toBe("false");
    expect(toggles().every(button => !button.disabled)).toBe(true);
    expect(links()).toBe(before);
    fireEvent.keyDown(window, { key: "f", ctrlKey: true });
    await waitFor(() => expect(document.getElementById("reader-find-status")!.textContent).toBe(place));
  });

  it("keeps a note across section jumps, passage jumps and the pin and margin editors", async () => {
    mocks.user = { id: "reader" };
    measureSavedLine();
    const point = { kind: "paragraph", key: "s53/2" };
    const saved = {
      id: "fav", item_uuid: "item", agreement_uuid: "A", note: "Old note",
      context: { section_uuid: "s53", section_title: "Section 5.3 Access", quote: "the", location: {
        region: "body", start: { ...point, offset: 8 }, end: { ...point, offset: 11 },
      } },
    };
    mocks.listFavorites.mockResolvedValue([saved]);
    renderReader("/agreements/A");
    const bookmark = await screen.findByRole("button", { name: "View saved passage" });
    const click = (name: string | RegExp) => fireEvent.click(screen.getByRole("button", { name }));
    fireEvent.click(bookmark);
    click("Pin to top");
    fireEvent.keyDown(document, { key: "Escape" });
    click("View saved excerpt");
    click("Edit note");
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Keep this draft" } });
    click("Go to §5.3");
    click("Saved excerpts (1)");
    expect(screen.getByRole("textbox")).toHaveProperty("value", "Keep this draft");
    click(/Go to passage/);
    fireEvent.click(bookmark);
    expect(screen.getByRole("textbox")).toHaveProperty("value", "Keep this draft");
    fireEvent.keyDown(document, { key: "Escape" });
    expect(mocks.patchFavorite).not.toHaveBeenCalled();
    click("View saved excerpt");
    mocks.patchFavorite.mockResolvedValue({ favorite: { ...saved, note: "Keep this draft" } });
    click("Save note");
    expect(await screen.findByText("Keep this draft")).toBeTruthy();
    expect(mocks.patchFavorite).toHaveBeenCalledExactlyOnceWith("fav", { note: "Keep this draft", base_note: "Old note" });
  });

  it("opens All excerpts through the router so a note draft stays in the current account", async () => {
    mocks.user = { id: "reader" };
    mocks.listFavorites.mockResolvedValue([{
      id: "fav", item_uuid: "item", agreement_uuid: "A", context: { section_uuid: "s53", quote: "Access text." },
    }]);
    renderReader("/agreements/A");
    fireEvent.click(await screen.findByRole("button", { name: "Saved excerpts (1)" }));
    fireEvent.click(screen.getByRole("button", { name: "Add note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Draft" } });
    fireEvent.click(screen.getByRole("link", { name: "All excerpts" }));
    await waitFor(() => expect(seen.location?.pathname).toBe("/account/excerpts"));
    expect(mocks.noteDrafts.items.get("fav")?.text).toBe("Draft");
    expect(mocks.patchFavorite).not.toHaveBeenCalled();
  });

  it("shares saved pins between the margin, Saved and pin strip without writing favorites", async () => {
    mocks.user = { id: "reader" };
    measureSavedLine();
    const highlights = mockHighlights();
    const point = { kind: "paragraph", key: "s53/2" };
    mocks.listFavorites.mockResolvedValue([8, 16].map(offset => ({
      id: "fav-" + offset, item_uuid: "item-" + offset, agreement_uuid: "A", note: "At " + offset,
      context: { section_uuid: "s53", quote: "the", location: {
        region: "body", start: { ...point, offset }, end: { ...point, offset: offset + 3 },
      } },
    })));
    renderReader("/agreements/A");
    const bookmark = await screen.findByRole("button", { name: "View 2 saved excerpts" });
    fireEvent.mouseEnter(bookmark);
    expect(highlights.get("reader-bookmark")?.map(r => r.startOffset)).toEqual([8, 16]);
    fireEvent.mouseLeave(bookmark);
    expect(highlights.has("reader-bookmark")).toBe(false);
    act(() => bookmark.focus());
    expect(highlights.get("reader-bookmark")).toHaveLength(2);
    act(() => bookmark.blur());
    expect(highlights.has("reader-bookmark")).toBe(false);
    expect(highlights.get("reader-saved")).toHaveLength(2);
    fireEvent.click(bookmark);
    const action = (offset: number, name: string) =>
      within(screen.getByText("At " + offset).closest("li")!).getByRole("button", { name });
    fireEvent.click(action(8, "Pin to top"));
    expect(action(8, "Unpin from top")).toBeTruthy();
    fireEvent.keyDown(document, { key: "Escape" });
    fireEvent.click(screen.getByRole("button", { name: "Saved excerpts (2)" }));
    expect(action(8, "Unpin from top")).toBeTruthy();
    fireEvent.click(action(16, "Pin to top"));
    expect(action(16, "Unpin from top")).toBeTruthy();
    const strip = within(screen.getByRole("region", { name: "Pinned excerpts" }));
    expect(strip.getAllByRole("button", { name: "View saved excerpt" })).toHaveLength(2);
    fireEvent.click(action(16, "Unpin from top"));
    expect(strip.getAllByRole("listitem")).toHaveLength(1);
    fireEvent.keyDown(document, { key: "Escape" });
    fireEvent.click(strip.getByRole("button", { name: "Jump to pinned excerpt" }));
    expect(highlights.get("reader-excerpt")?.[0].startOffset).toBe(8);
    fireEvent.click(strip.getByRole("button", { name: "View saved excerpt" }));
    expect(await screen.findByText("At 8")).toBeTruthy();
    fireEvent.keyDown(document, { key: "Escape" });
    fireEvent.click(strip.getByRole("button", { name: "Unpin excerpt" }));
    expect(screen.queryByRole("region", { name: "Pinned excerpts" })).toBeNull();
    expect(screen.getByRole("button", { name: "Saved excerpts (2)" })).toBeTruthy();
    expect(mocks.upsertFavorite).not.toHaveBeenCalled();
    expect(mocks.patchFavorite).not.toHaveBeenCalled();
    expect(mocks.deleteFavorite).not.toHaveBeenCalled();
  });

  it("returns to a mid-word selection in front matter with collapsed spaces, and manages it in place", async () => {
    mocks.user = { id: "reader" };
    const highlights = mockHighlights();
    measureSavedLine();
    storeNewExcerpts();
    const first = renderReader("/agreements/A");
    const paragraph = await screen.findByText("NOW, THEREFORE, in consideration of the parties");
    const node = paragraph.firstChild as Text;
    const range = document.createRange();
    range.setStart(node, "NOW, THEREFO".length);
    range.setEnd(node, node.length - "rties".length);
    fireEvent.pointerDown(paragraph, { button: 0 });
    const selection = window.getSelection()!;
    selection.addRange(range);
    const asDisplayed = vi.spyOn(selection, "toString").mockReturnValue("RE, in consideration of the pa");
    fireEvent.pointerUp(paragraph, { clientX: 200, clientY: 300 });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    asDisplayed.mockRestore();
    fireEvent.click(screen.getByRole("button", { name: "Save excerpt" }));
    await screen.findByRole("button", { name: "View saved passage" });
    const input = mocks.upsertFavorite.mock.calls[0][0];
    expect(input.context.quote).toBe("RE, in consideration of the pa");
    first.unmount();
    renderReader("/agreements/A");
    fireEvent.click(await screen.findByRole("button", { name: "Saved excerpts (1)" }));
    expect(highlights.get("reader-saved")![0].toString()).toBe("RE,  in consideration of the pa");
    fireEvent.click(await screen.findByRole("button", { name: /Go to passage/ }));
    await waitFor(() => expect(scrollTops()).toContain(1700 - LANDING_OFFSET));
    fireEvent.click(screen.getByRole("button", { name: "View saved passage" }));
    const bookmark = within(await screen.findByRole("dialog", { name: "Saved passage" }));
    expect(bookmark.getByText("Front matter")).toBeTruthy();
    expect(bookmark.getByText(input.context.quote).closest("button, a")).toBeNull();
    expect(bookmark.queryByText("Go to passage")).toBeNull();
    fireEvent.click(bookmark.getByRole("button", { name: "Pin to top" }));
    expect(within(screen.getByRole("region", { name: "Pinned excerpts" })).getByText("Front matter")).toBeTruthy();
    fireEvent.click(bookmark.getByRole("button", { name: "Unpin from top" }));
    fireEvent.click(bookmark.getByRole("button", { name: "Add note" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Note for Front matter" }), { target: { value: "Revised" } });
    mocks.patchFavorite.mockResolvedValue({ favorite: { ...input, id: "fav", agreement_uuid: "A", note: "Revised" } });
    fireEvent.keyDown(screen.getByRole("textbox", { name: "Note for Front matter" }), { key: "Enter" });
    await screen.findByText("Revised");
    expect(mocks.patchFavorite).toHaveBeenCalledWith("fav", { note: "Revised", base_note: null });
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    expect(mocks.deleteFavorite).not.toHaveBeenCalled();
    fireEvent.click(await screen.findByRole("button", { name: "Delete excerpt" }));
    await waitFor(() => expect(highlights.has("reader-saved")).toBe(false));
    expect(mocks.deleteFavorite).toHaveBeenCalledWith("excerpt", input.item_uuid, "fav");
    expect(screen.queryByRole("button", { name: "View saved passage" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Saved excerpts (1)" })).toBeNull();
  });

  it.each([
    { arrival: "same tab", entry: { pathname: "/agreements/A", state: { readerExcerpt: "8" } } },
    { arrival: "new tab", entry: "/agreements/A#excerpt=8" },
  ])("groups bookmarks on one line and gives the Account excerpt priority over section focus ($arrival)", async ({ entry }) => {
    mocks.user = { id: "reader" };
    measureSavedLine();
    const point = { kind: "paragraph", key: "s53/2" };
    mocks.listFavorites.mockResolvedValue([4, 8].map(offset => ({
      id: String(offset), agreement_uuid: "A", note: "At " + offset,
      context: { section_uuid: "s53", quote: "the", location: {
        region: "body", start: { ...point, offset }, end: { ...point, offset: offset + 3 },
      } },
    })));
    const highlights = mockHighlights();
    renderReader(entry, "s52");
    const group = await screen.findByRole("button", { name: "View 2 saved excerpts" });
    // The excerpt is near the top, so keep its heading in view as well.
    await waitFor(() => expect(scrollTops().at(-1)).toBe(TOPS.s53 - LANDING_OFFSET));
    expect(highlights.get("reader-excerpt")?.[0].startOffset).toBe(8);
    fireEvent.click(group);
    expect(await screen.findByText("At 4")).toBeTruthy();
    expect(screen.getByText("At 8")).toBeTruthy();
    expect(screen.queryByText("Go to passage")).toBeNull();
    fireEvent.keyDown(document, { key: "Escape" });
    const paragraph = screen.getByText("the the the the the the the the the");
    fireEvent.click(paragraph, { clientX: 130, clientY: 1710 });
    expect(await screen.findByText("At 8")).toBeTruthy();
    expect(screen.queryByText("At 4")).toBeNull();
    expect(screen.queryByText("Go to passage")).toBeNull();
  });

  it("keeps section focus when the linked excerpt is missing from the reader's account", async () => {
    mocks.user = { id: "another-reader" };
    renderReader("/agreements/A#excerpt=missing", "s52");
    await waitFor(() => expect(scrollTops().at(-1)).toBe(TOPS.s52 - LANDING_OFFSET));
    expect(mocks.listFavorites).toHaveBeenCalledWith("excerpt", "A");
  });

  it("saves only the third of nine identical words and restores it on a fresh visit", async () => {
    const highlights = mockHighlights();
    mocks.user = { id: "reader" };
    storeNewExcerpts();
    const first = renderReader("/agreements/A");
    const words = "the the the the the the the the the";
    const paragraph = await screen.findByText(words);
    const range = document.createRange();
    range.setStart(paragraph.firstChild!, 8);
    range.setEnd(paragraph.firstChild!, 11);
    fireEvent.pointerDown(paragraph, { button: 0 });
    window.getSelection()!.addRange(range);
    fireEvent.pointerUp(paragraph, { clientX: 240, clientY: 300 });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Note (optional)" }), { target: { value: "Third word" } });
    fireEvent.click(screen.getByRole("button", { name: "Save excerpt" }));
    await screen.findByRole("button", { name: "Saved excerpts (1)" });
    first.unmount();
    expect(highlights.has("reader-saved")).toBe(false);

    const second = renderReader("/agreements/A");
    const reopened = await screen.findByText(words);
    const saved = await screen.findByRole("button", { name: "Saved excerpts (1)" });
    expect(mocks.listFavorites).toHaveBeenLastCalledWith("excerpt", "A");
    const marks = highlights.get("reader-saved")!;
    expect(marks).toHaveLength(1);
    expect(marks[0].startContainer).toBe(reopened.firstChild);
    expect([marks[0].startOffset, marks[0].endOffset, marks[0].toString()]).toEqual([8, 11, "the"]);
    fireEvent.click(saved);
    expect(await screen.findByText("Third word")).toBeTruthy();
    expect(screen.queryByRole("region", { name: "Pinned excerpts" })).toBeNull();
    fireEvent.keyDown(document, { key: "Escape" });
    (reopened.firstChild as Text).splitText(8);
    await waitFor(() => expect(highlights.get("reader-saved")![0].startContainer).toBe(reopened.lastChild));
    expect(highlights.get("reader-saved")![0].toString()).toBe("the");
    mocks.user = null;
    second.rerenderWithFocus();
    expect(highlights.has("reader-saved")).toBe(false);
    expect(screen.queryByRole("button", { name: "Saved excerpts (1)" })).toBeNull();
  });

  it("requires both ends of a saved passage across paragraphs, including after collapsing and reopening", async () => {
    const highlights = mockHighlights();
    mocks.user = { id: "reader" };
    const location = {
      region: "body",
      start: { kind: "paragraph", key: "s53/0", offset: 7 },
      end: { kind: "paragraph", key: "s53/1", offset: 6 },
    };
    mocks.listFavorites.mockResolvedValue([
      { id: "one", agreement_uuid: "A", context: { section_uuid: "s53", quote: "text.\n\nNotice", location } },
      { id: "two", agreement_uuid: "A", context: {
        section_uuid: "s53", quote: "text.", location: { ...location, end: { ...location.end, key: "missing" } },
      } },
    ]);
    renderReader("/agreements/A");
    await screen.findByRole("button", { name: "Saved excerpts (2)" });
    const marked = () => Array.from(highlights.get("reader-saved") ?? [], range => range.toString());
    await waitFor(() => expect(marked()).toEqual(["text.Notice"]));
    const section = within(screen.getByText("Access text.").closest<HTMLElement>("[data-section-uuid]")!);
    fireEvent.click(section.getByRole("button", { name: "Collapse section" }));
    await waitFor(() => expect(marked()).toEqual([]));
    fireEvent.click(section.getByRole("button", { name: "Expand section" }));
    await waitFor(() => expect(marked()).toEqual(["text.Notice"]));
  });

  it("says that the section of a saved passage is gone", async () => {
    mocks.user = { id: "u1" };
    mocks.listFavorites.mockResolvedValue([{
      id: "8", item_type: "excerpt", item_uuid: "e8", agreement_uuid: "A", note: null,
      context: {
        quote: "Access text.", section_uuid: "gone", section_title: "Section 9.9 Gone", agreement_uuid: "A",
        location: { region: "body", start: { kind: "paragraph", key: "gone/0", offset: 0 }, end: { kind: "paragraph", key: "gone/0", offset: 12 } },
      },
    }]);
    render(<Toaster />);
    renderReader("/agreements/A");
    await documentRendered();
    fireEvent.click(await screen.findByRole("button", { name: "Saved excerpts (1)" }));
    fireEvent.click(await screen.findByRole("button", { name: /Go to passage/ }));
    await screen.findByText("This section is no longer in this agreement.");
  });

  it("shows ambiguous and stale quotes without relocating them or showing another agreement’s saves", async () => {
    const highlights = mockHighlights();
    mocks.user = { id: "reader" };
    const start = { kind: "paragraph", key: "s53/0", offset: 0 };
    const location = { region: "body", start, end: { ...start, offset: 5 } };
    mocks.listFavorites.mockResolvedValue([
      { id: "one", agreement_uuid: "A", context: { section_uuid: "s53", quote: "Notice" } },
      { id: "two", agreement_uuid: "A", context: { section_uuid: "s53", quote: "Buyer", location } },
      { id: "three", agreement_uuid: "A", context: { section_uuid: "s53", quote: "Access text." } },
      { id: "four", agreement_uuid: "B", context: { section_uuid: "s53", quote: "Seller" } },
      { id: "five", agreement_uuid: "A", context: { section_uuid: "s53", quote: "Access" } },
    ]);
    renderReader("/agreements/A");
    fireEvent.click(await screen.findByRole("button", { name: "Saved excerpts (4)" }));
    const menu = within(await screen.findByRole("dialog", { name: "Saved in this agreement" }));
    expect(menu.getByText("Notice")).toBeTruthy();
    expect(menu.getByText("Access")).toBeTruthy();
    expect(menu.getByText("Buyer")).toBeTruthy();
    expect(menu.queryByText("Seller")).toBeNull();
    expect(Array.from(highlights.get("reader-saved")!, range => range.toString())).toEqual(["Access text."]);
  });

  it("uses the release point even when the selection spans lines and the browser reports a late change", async () => {
    mocks.user = { id: "user1" };
    renderReader("/agreements/A");
    await documentRendered();
    const text = screen.getByText("Access text.");
    fireEvent.pointerDown(text, { pointerType: "mouse" });
    selectReaderText();
    fireEvent.pointerUp(text, { pointerType: "mouse", clientX: 262, clientY: 252 });
    fireEvent(document, new Event("selectionchange"));
    await act(async () => { await new Promise(resolve => setTimeout(resolve, 150)); });
    const actions = screen.getByRole("dialog", { name: "Selected text" });
    expect(actions.style.left).toContain("262px");
    expect(actions.style.top).toBe("264px");
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("pins the adjusted text when the browser updates a released range in place", async () => {
    mocks.user = { id: "user1" };
    renderReader("/agreements/A");
    await documentRendered();
    const text = screen.getByText("Access text.");
    fireEvent.pointerDown(text, { pointerType: "mouse" });
    selectReaderText();
    fireEvent.pointerUp(text, { pointerType: "mouse", clientX: 262, clientY: 252 });
    const range = window.getSelection()!.getRangeAt(0);
    range.setEnd(text.firstChild!, "Access".length);
    fireEvent(document, new Event("selectionchange"));
    fireEvent.click(screen.getByRole("button", { name: "Pin to top" }));
    expect(within(screen.getByRole("region", { name: "Pinned excerpts" })).getByText("Access")).toBeTruthy();
  });

  it("anchors keyboard selections to the end of the last line", async () => {
    mocks.user = { id: "user1" };
    renderReader("/agreements/A");
    await documentRendered();
    selectReaderText();
    const actions = await screen.findByRole("dialog", { name: "Selected text" });
    expect(actions.style.left).toContain("250px");
    expect(actions.style.top).toBe("273px");
  });

  it("stacks pins, reuses a repeated passage and lets each row save and unpin independently", async () => {
    mocks.user = { id: "user1" };
    renderReader("/agreements/A");
    await documentRendered();
    for (const passage of ["Access text.", "Section 5.2 Conduct.", "Access text."]) {
      selectReaderText(passage);
      fireEvent.click(await screen.findByRole("button", { name: "Pin to top" }));
    }
    const pins = within(screen.getByRole("region", { name: "Pinned excerpts" }));
    const rows = pins.getAllByRole("listitem");
    expect(rows).toHaveLength(2);
    expect(within(rows[0]).getByText("§5.3")).toBeTruthy();
    expect(within(rows[0]).getByText("Access text.")).toBeTruthy();
    expect(within(rows[1]).getByText("§5.2")).toBeTruthy();
    expect(within(rows[1]).getByText("Section 5.2 Conduct.")).toBeTruthy();
    fireEvent.click(within(rows[1]).getByRole("button", { name: "Save pinned excerpt" }));
    const dialog = await screen.findByRole("dialog", { name: "Save excerpt" });
    expect(within(dialog).getByRole("blockquote").textContent).toBe("Section 5.2 Conduct.");
    expect(within(dialog).getByRole("textbox", { name: "Note (optional)" })).toBeTruthy();
    fireEvent.click(within(dialog).getByRole("button", { name: "Close" }));
    fireEvent.click(within(rows[0]).getByRole("button", { name: "Unpin excerpt" }));
    expect(within(pins.getByRole("listitem")).getByText("Section 5.2 Conduct.")).toBeTruthy();
    expect(mocks.upsertFavorite).not.toHaveBeenCalled();
  });

  it("jumps to the pinned words after their section unmounts without opening Save", async () => {
    mocks.user = { id: "user1" };
    renderReader("/agreements/A");
    await documentRendered();
    const paragraph = screen.getByText("Access text.");
    const selection = document.createRange();
    selection.setStart(paragraph.firstChild!, 7);
    selection.setEnd(paragraph.firstChild!, 11);
    fireEvent.pointerDown(paragraph, { button: 0 });
    window.getSelection()!.addRange(selection);
    fireEvent.pointerUp(paragraph, { clientX: 200, clientY: 320 });
    fireEvent.click(screen.getByRole("button", { name: "Pin to top" }));
    const section = paragraph.closest<HTMLElement>("[data-section-uuid]")!;
    fireEvent.click(within(section).getByRole("button", { name: "Collapse section" }));
    expect(paragraph.isConnected).toBe(false);

    // The selected line is well below the section heading.
    const measured: string[] = [];
    vi.spyOn(document, "createRange").mockImplementation(() => {
      const range = new Range();
      range.getClientRects = () => {
        measured.push(range.toString());
        return Object.assign([new DOMRect(20, 1950, 65, 20)], { item: () => null });
      };
      return range;
    });
    fireEvent.click(screen.getByRole("button", { name: "Jump to pinned excerpt" }));
    await waitFor(() => expect(scrollTops()).toContain(1950 - LANDING_OFFSET));
    expect(measured).toEqual(["text"]);
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(mocks.upsertFavorite).not.toHaveBeenCalled();
  });

  it("distinguishes repeated words by position but ignores spaces at the selection edges", async () => {
    mocks.user = { id: "user1" };
    renderReader("/agreements/A");
    const paragraph = await screen.findByText("Notice to Buyer. Notice to Seller.");
    const previous = screen.getByText("Access text.").firstChild as Text;
    previous.appendData(" ");
    const second = "Notice to Buyer. ".length;
    for (const [node, start, end] of [
      [paragraph.firstChild!, 0, 6],
      [previous, "Access text.".length, 6],
      [paragraph.firstChild!, second, second + 6],
      [paragraph.firstChild!, second - 1, second + 7],
    ] as const) {
      const range = document.createRange();
      range.setStart(node, start);
      range.setEnd(paragraph.firstChild!, end);
      fireEvent.pointerDown(paragraph, { button: 0 });
      window.getSelection()!.addRange(range);
      fireEvent.pointerUp(paragraph, { clientX: 200, clientY: 320 });
      fireEvent.click(screen.getByRole("button", { name: "Pin to top" }));
    }
    const pins = screen.getAllByRole("button", { name: "Jump to pinned excerpt", description: "§5.3 Notice" });
    expect(screen.getAllByRole("button", { name: "Unpin excerpt", description: "§5.3 Notice" })).toHaveLength(2);
    expect(pins).toHaveLength(2);
    for (const pin of pins) {
      expect(within(pin).getByText("§5.3")).toBeTruthy();
      expect(within(pin).getByText("Notice")).toBeTruthy();
    }
  });

  it("leaves signed-out selections alone", async () => {
    renderReader("/agreements/A");
    await documentRendered();
    selectReaderText();
    await act(async () => { await new Promise(resolve => setTimeout(resolve, 150)); });
    expect(window.getSelection()?.toString()).toBe("Access text.");
    expect(screen.queryByRole("dialog", { name: "Selected text" })).toBeNull();
  });

  it("pins without a write, allows unpinning and clears pins on account changes", async () => {
    mocks.user = { id: "user1" };
    const { rerenderWithFocus } = renderReader("/agreements/A");
    await documentRendered();
    for (let attempt = 0; attempt < 2; attempt++) {
      selectReaderText();
      const pin = await screen.findByRole("button", { name: "Pin to top" });
      fireEvent.keyDown(document, { key: "Tab" });
      expect(document.activeElement).toBe(pin);
      fireEvent.click(pin);
      expect(within(screen.getByRole("region", { name: "Pinned excerpts" })).getByText("Access text.")).toBeTruthy();
      if (attempt === 0) fireEvent.click(screen.getByRole("button", { name: "Unpin excerpt" }));
    }
    mocks.user = { id: "user2" };
    rerenderWithFocus();
    expect(screen.queryByRole("region", { name: "Pinned excerpts" })).toBeNull();
    expect(mocks.upsertFavorite).not.toHaveBeenCalled();
  });

  it("saves a pin without a note once and can still open the full passage", async () => {
    mocks.user = { id: "user1" };
    storeNewExcerpts();
    renderReader("/agreements/A");
    await documentRendered();
    selectReaderText();
    fireEvent.click(await screen.findByRole("button", { name: "Pin to top" }));
    fireEvent.click(screen.getByRole("button", { name: "Save pinned excerpt" }));
    fireEvent.keyDown(screen.getByRole("textbox", { name: "Note (optional)" }), { key: "Enter" });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    fireEvent.click(await screen.findByRole("button", { name: "View saved excerpt" }));
    expect(await screen.findByRole("dialog", { name: "Saved excerpt" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Save excerpt" })).toBeNull();
    expect(mocks.upsertFavorite).toHaveBeenCalledTimes(1);
    expect(mocks.upsertFavorite.mock.calls[0][0].note).toBeNull();
  });

  const accessPoint = { kind: "paragraph", key: "s53/0" };
  const savedAccess = {
    id: "existing", item_uuid: "selection", agreement_uuid: "A", note: "Original note",
    context: { section_uuid: "s53", quote: "Access text.", location: {
      region: "body", start: { ...accessPoint, offset: 0 }, end: { ...accessPoint, offset: 12 },
    } },
  };

  it.each([false, true])("recognizes an existing save after pinning during the first read (typing: %s)", async typing => {
    mocks.user = { id: "reader" };
    let finish!: () => void;
    mocks.listFavorites.mockReturnValue(new Promise(resolve => { finish = () => resolve([savedAccess]); }));
    renderReader("/agreements/A");
    await documentRendered();
    selectReaderText();
    fireEvent.click(await screen.findByRole("button", { name: "Pin to top" }));
    if (typing) {
      fireEvent.click(screen.getByRole("button", { name: "Save pinned excerpt" }));
      const input = screen.getByRole("textbox");
      fireEvent.change(input, { target: { value: "New thought" } });
      fireEvent.keyDown(input, { key: "Enter" });
      expect(screen.getByRole("button", { name: "Checking saved excerpts…" })).toHaveProperty("disabled", true);
    }
    await act(async () => finish());
    if (!typing) fireEvent.click(await screen.findByRole("button", { name: "View saved excerpt" }));
    await screen.findByRole("dialog", { name: "Saved excerpt" });
    expect(screen.queryByRole("button", { name: "Save excerpt" })).toBeNull();
    expect(mocks.upsertFavorite).not.toHaveBeenCalled();
    expect(mocks.patchFavorite).not.toHaveBeenCalled();
    if (typing) {
      const combined = "Original note\n\nNew thought";
      expect(screen.getByRole("textbox")).toHaveProperty("value", combined);
      mocks.patchFavorite.mockResolvedValue({ favorite: { ...savedAccess, note: combined } });
      fireEvent.click(screen.getByRole("button", { name: "Save note" }));
      await waitFor(() => expect(mocks.patchFavorite).toHaveBeenCalledExactlyOnceWith("existing", { note: combined, base_note: "Original note" }));
    } else {
      expect(screen.getByText("Original note")).toBeTruthy();
    }
  });

  it("keeps a stale pin separate from a current selection at the same offsets", async () => {
    mocks.user = { id: "reader" };
    mocks.listFavorites.mockResolvedValue([{ ...savedAccess, context: { ...savedAccess.context, quote: "Wrong quote." } }]);
    mocks.upsertFavorite.mockImplementation(savedExcerpt);
    renderReader("/agreements/A");
    const saved = await screen.findByRole("button", { name: "Saved excerpts (1)" });
    fireEvent.click(saved);
    fireEvent.click(await screen.findByRole("button", { name: "Pin to top" }));
    fireEvent.keyDown(document, { key: "Escape" });
    await waitFor(() => expect(document.activeElement).toBe(saved));
    selectReaderText();
    fireEvent.click(await screen.findByRole("button", { name: "Pin to top" }));
    const pins = within(screen.getByRole("region", { name: "Pinned excerpts" }));
    expect(pins.getByText("Wrong quote.")).toBeTruthy();
    expect(pins.getByText("Access text.")).toBeTruthy();
    fireEvent.click(pins.getByRole("button", { name: "Save pinned excerpt" }));
    expect(screen.getByRole("blockquote").textContent).toBe("Access text.");
    fireEvent.click(screen.getByRole("button", { name: "Save excerpt" }));
    const both = await screen.findByRole("button", { name: "Saved excerpts (2)" });
    const input = mocks.upsertFavorite.mock.calls[0][0];
    expect(input.item_uuid).not.toBe(savedAccess.item_uuid);
    expect(input.context).toMatchObject(savedAccess.context);
    expect(mocks.patchFavorite).not.toHaveBeenCalled();
    fireEvent.click(both);
    const list = within(await screen.findByRole("dialog", { name: "Saved in this agreement" }));
    const stale = within(list.getByText("Wrong quote.").closest("li")!);
    fireEvent.click(stale.getByRole("button", { name: "Unpin from top" }));
    expect(pins.queryByText("Wrong quote.")).toBeNull();
    expect(pins.getByText("Access text.")).toBeTruthy();
  });

  it("opens the confirmed pin and its note even when the list cannot refresh", async () => {
    mocks.user = { id: "user1" };
    mocks.listFavorites.mockResolvedValue([{ id: "other", item_uuid: "old", agreement_uuid: "A", context: { quote: "Other" } }]);
    mocks.upsertFavorite.mockImplementation(async input => {
      mocks.listFavorites.mockRejectedValue(new Error("offline"));
      return savedExcerpt(input);
    });
    const { client } = renderReader("/agreements/A");
    await screen.findByRole("button", { name: "Saved excerpts (1)" });
    selectReaderText();
    fireEvent.click(await screen.findByRole("button", { name: "Pin to top" }));
    fireEvent.click(screen.getByRole("button", { name: "Save pinned excerpt" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Check the filing" } });
    fireEvent.click(screen.getByRole("button", { name: "Save excerpt" }));
    await screen.findByRole("button", { name: "Saved excerpts (2)" });
    const queryKey = [...keys.favorites.excerpts("user1"), "A"];
    await act(async () => { await client.refetchQueries({ queryKey }); });
    await screen.findByRole("button", { name: "Couldn’t load saved excerpts" });
    fireEvent.click(screen.getByRole("button", { name: "View saved excerpt" }));
    expect(await screen.findByText("Check the filing")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Save excerpt" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Edit note" }));
    expect(screen.getByRole("textbox")).toHaveProperty("value", "Check the filing");
    mocks.patchFavorite.mockResolvedValue({ favorite: { note: "Revised" } });
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Revised" } });
    fireEvent.click(screen.getByRole("button", { name: "Save note" }));
    await screen.findByText("Revised");
    expect(mocks.patchFavorite).toHaveBeenCalledExactlyOnceWith("fav", { note: "Revised", base_note: "Check the filing" });
    expect(mocks.upsertFavorite).toHaveBeenCalledOnce();
    expect(client.getQueryData(queryKey)).toMatchObject([
      { id: "fav", note: "Revised", agreement_uuid: "A" }, { id: "other" },
    ]);
    expect(client.getQueryData(keys.favorites.excerpts("user1"))).toBeUndefined();
  });

  it("keeps saves local while the first list is unavailable and retries without another write", async () => {
    mocks.user = { id: "user1" };
    mocks.listFavorites.mockRejectedValue(new Error("offline"));
    let resume!: () => void;
    mocks.upsertFavorite.mockImplementation(async input => {
      mocks.listFavorites.mockReturnValue(new Promise((_resolve, reject) => {
        resume = () => reject(new Error("offline"));
      }));
      return savedExcerpt(input);
    });
    const { client } = renderReader("/agreements/A");
    await screen.findByRole("button", { name: "Couldn’t load saved excerpts" });
    selectReaderText();
    fireEvent.click(await screen.findByRole("button", { name: "Pin to top" }));
    fireEvent.click(screen.getByRole("button", { name: "Save pinned excerpt" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Do not lose this" } });
    fireEvent.click(screen.getByRole("button", { name: "Save excerpt" }));
    fireEvent.click(await screen.findByRole("button", { name: "View saved excerpt" }));
    expect(await screen.findByText("Do not lose this")).toBeTruthy();
    expect(screen.queryByRole("textbox")).toBeNull();
    await act(async () => resume());
    const retry = await screen.findByRole("button", { name: "Retry" });
    expect(client.getQueryData([...keys.favorites.excerpts("user1"), "A"])).toBeUndefined();
    mocks.listFavorites.mockResolvedValue([{ ...mocks.upsertFavorite.mock.calls[0][0], id: "fav", agreement_uuid: "A" }]);
    fireEvent.click(retry);
    expect(await screen.findByRole("button", { name: "Edit note" })).toBeTruthy();
    expect(mocks.upsertFavorite).toHaveBeenCalledOnce();
  });

  it("keeps a late save out of another account’s pins and saved excerpts", async () => {
    mocks.user = { id: "user1" };
    let finish!: () => void;
    mocks.upsertFavorite.mockImplementation(input => new Promise(resolve => {
      finish = () => resolve(savedExcerpt(input));
    }));
    const { client, rerenderWithFocus } = renderReader("/agreements/A");
    await documentRendered();
    selectReaderText();
    fireEvent.click(await screen.findByRole("button", { name: "Pin to top" }));
    fireEvent.click(screen.getByRole("button", { name: "Save pinned excerpt" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Private note" } });
    fireEvent.click(screen.getByRole("button", { name: "Save excerpt" }));
    mocks.user = { id: "user2" };
    rerenderWithFocus();
    const queryKey = [...keys.favorites.excerpts("user2"), "A"];
    await waitFor(() => expect(client.getQueryData(queryKey)).toEqual([]));
    await act(async () => finish());
    expect(client.getQueryData(queryKey)).toEqual([]);
    expect(screen.queryByText("Private note")).toBeNull();
    expect(screen.queryByRole("button", { name: "View saved excerpt" })).toBeNull();
    selectReaderText();
    fireEvent.click(await screen.findByRole("button", { name: "Save" }));
    expect(screen.getByRole("textbox", { name: "Note (optional)" })).toHaveProperty("value", "");
  });

  it("saves from the note with Enter, leaving Shift+Enter and composition to the editor", async () => {
    mocks.user = { id: "user1" };
    mocks.upsertFavorite.mockImplementation(savedExcerpt);
    renderReader("/agreements/A");
    await documentRendered();
    selectReaderText();
    fireEvent.click(await screen.findByRole("button", { name: "Save" }));
    const note = screen.getByRole("textbox", { name: "Note (optional)" });
    await waitFor(() => expect(document.activeElement).toBe(note));
    expect(note.getAttribute("aria-describedby")).toBe(screen.getByText("Enter to save · Shift+Enter for a new line").id);
    fireEvent.change(note, { target: { value: "First" } });
    expect(fireEvent.keyDown(note, { key: "Enter", shiftKey: true })).toBe(true);
    expect(fireEvent.keyDown(note, { key: "Enter", isComposing: true })).toBe(true);
    expect(fireEvent.keyDown(note, { key: "Enter", keyCode: 229 })).toBe(true);
    expect(fireEvent.keyDown(note, { key: "Enter", repeat: true })).toBe(false);
    expect(mocks.upsertFavorite).not.toHaveBeenCalled();
    fireEvent.change(note, { target: { value: "First\nSecond" } });
    expect(fireEvent.keyDown(note, { key: "Enter" })).toBe(false);
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(mocks.upsertFavorite).toHaveBeenCalledTimes(1);
    expect(mocks.upsertFavorite.mock.calls[0][0].note).toBe("First\nSecond");
  });

  it("says why the server refused an excerpt, and keeps the note", async () => {
    mocks.user = { id: "user1" };
    const message = "Note must be at most 10,000 characters.";
    mocks.upsertFavorite.mockRejectedValueOnce(new ApiError({ message, status: 400, serverMessage: message }));
    renderReader("/agreements/A");
    await documentRendered();
    selectReaderText();
    fireEvent.click(await screen.findByRole("button", { name: "Save" }));
    const note = screen.getByRole("textbox", { name: "Note (optional)" });
    fireEvent.change(note, { target: { value: "Too long" } });
    fireEvent.click(screen.getByRole("button", { name: "Save excerpt" }));
    expect((await screen.findByRole("alert")).textContent).toBe(`${message} Your note is still here.`);
    expect(note).toHaveProperty("value", "Too long");
  });

  it("keeps the source, note and selection ID when retrying a failed save", async () => {
    mocks.user = { id: "user1" };
    mocks.upsertFavorite.mockRejectedValueOnce(new Error("offline")).mockImplementation(savedExcerpt);
    renderReader("/agreements/A");
    await documentRendered();
    selectReaderText();
    fireEvent.click(await screen.findByRole("button", { name: "Save" }));
    const note = screen.getByRole("textbox", { name: "Note (optional)" });
    fireEvent.change(note, { target: { value: "  Review this  " } });
    const save = screen.getByRole("button", { name: "Save excerpt" });
    fireEvent.keyDown(note, { key: "Enter" });
    await screen.findByText(/Could not save this excerpt/);
    expect(document.activeElement).toBe(note);
    expect(note).toHaveProperty("readOnly", false);
    expect(mocks.upsertFavorite).toHaveBeenCalledWith({
      item_type: "excerpt",
      item_uuid: expect.any(String),
      note: "Review this",
      context: {
        agreement_uuid: "A", section_uuid: "s53", section_title: "Section 5.3 Access",
        quote: "Access text.", target: "Acme Corp", acquirer: "Buyer Inc",
        location: {
          region: "body",
          start: { kind: "paragraph", key: "s53/0", offset: 0 },
          end: { kind: "paragraph", key: "s53/0", offset: 12 },
        },
      },
    });
    fireEvent.click(save);
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(mocks.upsertFavorite.mock.calls[1]).toEqual(mocks.upsertFavorite.mock.calls[0]);
  });
});

describe("AgreementReader notes on unsaved passages", () => {
  const note = () => screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Note (optional)" });
  const type = (value: string) => fireEvent.change(note(), { target: { value } });
  const closed = () => waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  const close = async () => {
    fireEvent.keyDown(document, { key: "Escape" });
    await closed();
  };
  async function openSave(text?: string) {
    selectReaderText(text);
    fireEvent.click(await screen.findByRole("button", { name: "Save" }));
  }
  const other = "Section 5.2 Conduct.";
  const save = () => fireEvent.click(screen.getByRole("button", { name: "Save excerpt" }));

  it.each(["Escape", "a click on the dimmed page", "the close button", "leaving the agreement"])(
    "shows a typed note again after %s, for its own passage only", async how => {
      mocks.user = { id: "reader" };
      storeNewExcerpts();
      let view = renderReader("/agreements/A");
      await documentRendered();
      const dismiss = async () => {
        if (how === "Escape") return close();
        if (how === "the close button") fireEvent.click(screen.getByRole("button", { name: "Close" }));
        else if (how === "leaving the agreement") {
          view.unmount();
          view = renderReader("/agreements/A");
          return documentRendered();
        } else {
          await act(() => new Promise(resolve => setTimeout(resolve)));
          const overlay = screen.getByRole("dialog").previousElementSibling!;
          fireEvent.pointerDown(overlay, { button: 0 });
          fireEvent.click(overlay);
        }
        return closed();
      };
      await openSave();
      type("For the first");
      await dismiss();
      await openSave(other);
      expect(note().value).toBe("");
      type("For the second");
      await dismiss();
      expect(mocks.upsertFavorite).not.toHaveBeenCalled();
      await openSave();
      expect(note().value).toBe("For the first");
      save();
      await closed();
      expect(mocks.upsertFavorite.mock.calls[0][0]).toMatchObject({ note: "For the first", context: { quote: "Access text." } });
      await openSave(other);
      expect(note().value).toBe("For the second");
      // An empty note leaves nothing to keep.
      type(" ");
      await dismiss();
      await openSave(other);
      expect(note().value).toBe("");
      expect(mocks.noteDrafts.items.size).toBe(0);
    });

  it("shows a kept note from the pin of its passage, and to its own account only", async () => {
    mocks.user = { id: "one" };
    const { rerenderWithFocus } = renderReader("/agreements/A");
    await documentRendered();
    await openSave();
    type("Private");
    await close();
    selectReaderText();
    fireEvent.click(await screen.findByRole("button", { name: "Pin to top" }));
    fireEvent.click(screen.getByRole("button", { name: "Save pinned excerpt" }));
    expect(note().value).toBe("Private");
    await close();
    mocks.user = { id: "two" };
    rerenderWithFocus();
    await openSave();
    expect(note().value).toBe("");
  });

  it("adds a kept note once to a passage that another tab saved", async () => {
    mocks.user = { id: "reader" };
    const first = renderReader("/agreements/A");
    await documentRendered();
    await openSave();
    type("Mine");
    await close();
    first.unmount();
    const point = { kind: "paragraph", key: "s53/0" };
    mocks.listFavorites.mockResolvedValue([{
      id: "fav", item_uuid: "theirs", agreement_uuid: "A", note: "Theirs", context: { quote: "Access text.", location: {
        region: "body", start: { ...point, offset: 0 }, end: { ...point, offset: 12 },
      } },
    }]);
    renderReader("/agreements/A");
    await screen.findByRole("button", { name: "Saved excerpts (1)" });
    for (let visit = 0; visit < 2; visit++) {
      await openSave();
      expect(screen.getByRole("textbox")).toHaveProperty("value", "Theirs\n\nMine");
      if (!visit) await close();
    }
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await close();
    await openSave();
    expect(screen.getByText("Theirs")).toBeTruthy();
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(mocks.upsertFavorite).not.toHaveBeenCalled();
    expect(mocks.patchFavorite).not.toHaveBeenCalled();
  });

  it("does not write over a newer note when the failed save did arrive", async () => {
    mocks.user = { id: "reader" };
    mocks.upsertFavorite.mockImplementationOnce(async input => {
      // Another tab has edited the note since.
      mocks.listFavorites.mockResolvedValue([{ ...input, id: "fav", agreement_uuid: "A", note: "Newer" }]);
      throw new Error("The answer was lost");
    });
    renderReader("/agreements/A");
    await documentRendered();
    await openSave();
    type("First");
    save();
    await screen.findByText(/Could not save this excerpt/);
    await close();
    await openSave();
    expect(note().value).toBe("First");
    type("First, longer");
    save();
    await screen.findByRole("dialog", { name: "Saved excerpt" });
    expect(screen.getByRole("textbox")).toHaveProperty("value", "Newer\n\nFirst, longer");
    expect(mocks.upsertFavorite).toHaveBeenCalledOnce();
  });

  it("shows a note once when its own first save arrived and only the answer was lost", async () => {
    mocks.user = { id: "reader" };
    mocks.upsertFavorite.mockImplementationOnce(async input => {
      mocks.listFavorites.mockResolvedValue([{ ...input, id: "fav", agreement_uuid: "A" }]);
      throw new Error("The answer was lost");
    });
    renderReader("/agreements/A");
    await documentRendered();
    await openSave();
    type(" First ");
    save();
    await screen.findByText(/Could not save this excerpt/);
    type("First, longer");
    save();
    await screen.findByRole("dialog", { name: "Saved excerpt" });
    expect(screen.getByRole("textbox")).toHaveProperty("value", "First, longer");
    expect(mocks.upsertFavorite).toHaveBeenCalledOnce();
  });

  it("closes on one Escape when it opened again before its closing animation ended", async () => {
    const computed = window.getComputedStyle.bind(window);
    vi.spyOn(window, "getComputedStyle").mockImplementation((element, pseudo) => {
      const style = computed(element, pseudo);
      // Radix keeps the style and reads the animation of each state from it.
      return element.getAttribute("role") === "dialog" ? new Proxy(style, { get: (target, key) => {
        const value = key === "animationName" ? element.getAttribute("data-state") : Reflect.get(target, key);
        return typeof value === "function" ? value.bind(target) : value;
      } }) : style;
    });
    mocks.user = { id: "reader" };
    storeNewExcerpts();
    render(<Toaster />);
    renderReader("/agreements/A");
    await documentRendered();
    selectReaderText();
    fireEvent.click(await screen.findByRole("button", { name: "Pin to top" }));
    fireEvent.click(screen.getByRole("button", { name: "Save pinned excerpt" }));
    save();
    await screen.findByText("Excerpt saved");
    // Still on the page, on its way out.
    expect(document.querySelector('[role="dialog"][data-state="closed"]')).toBeTruthy();
    fireEvent.click(document.querySelector('[aria-label="View saved excerpt"]')!);
    await waitFor(() => expect(document.querySelector('[role="dialog"][data-state="open"]')).toBeTruthy());
    fireEvent.keyDown(document, { key: "Escape" });
    expect(document.querySelector('[role="dialog"][data-state="open"]')).toBeNull();
  });

  it("tries again with the same id after the dialog closed on a failed save", async () => {
    mocks.user = { id: "reader" };
    mocks.upsertFavorite.mockRejectedValueOnce(new Error("offline")).mockImplementation(savedExcerpt);
    renderReader("/agreements/A");
    await documentRendered();
    await openSave();
    type("Keep");
    save();
    await screen.findByText(/Could not save this excerpt/);
    await close();
    await openSave();
    save();
    await closed();
    expect(mocks.upsertFavorite.mock.calls[1]).toEqual(mocks.upsertFavorite.mock.calls[0]);
  });

  it.each(["offline", "with a failed read"])("does not send a save again %s, and shows the error at once", async how => {
    mocks.user = { id: "reader" };
    mocks.upsertFavorite.mockRejectedValueOnce(new Error("offline"));
    renderReader("/agreements/A");
    await documentRendered();
    await openSave();
    type("Keep");
    save();
    await screen.findByText(/Could not save this excerpt/);
    mocks.listFavorites.mockRejectedValue(new Error("Failed to fetch"));
    if (how === "offline") onlineManager.setOnline(false);
    try {
      save();
      expect(screen.queryByText(/Could not save this excerpt/)).toBeNull();
      await screen.findByText(/Could not save this excerpt/);
      expect(screen.getByRole("button", { name: "Save excerpt" })).toHaveProperty("disabled", false);
      expect(note().value).toBe("Keep");
      await close();
      expect(mocks.upsertFavorite).toHaveBeenCalledOnce();
    } finally {
      onlineManager.setOnline(true);
    }
  });

  it.each(["Closed", "Canceled"])("does not add a second excerpt after a failed save without a note (%s)", async how => {
    mocks.user = { id: "reader" };
    mocks.upsertFavorite.mockRejectedValueOnce(new Error("offline")).mockImplementation(savedExcerpt);
    renderReader("/agreements/A");
    await documentRendered();
    await openSave();
    if (how === "Canceled") type("Discard");
    save();
    await screen.findByText(/Could not save this excerpt/);
    if (how === "Canceled") fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    else fireEvent.keyDown(document, { key: "Escape" });
    await closed();
    await openSave();
    expect(note().value).toBe("");
    expect(screen.queryByText(/unsaved changes/)).toBeNull();
    save();
    await closed();
    const [first, second] = mocks.upsertFavorite.mock.calls.map(([input]) => input);
    expect(second.item_uuid).toBe(first.item_uuid);
    expect(second.note).toBeNull();
    expect(mocks.noteDrafts.items.size).toBe(0);
  });

  it("marks a note that comes back, lets the person go to the section, and discards it on Cancel", async () => {
    mocks.user = { id: "reader" };
    renderReader("/agreements/A");
    await documentRendered();
    await openSave();
    expect(screen.queryByText(/unsaved changes/)).toBeNull();
    type("Kept");
    fireEvent.click(screen.getByRole("button", { name: "Go to §5.3" }));
    await closed();
    await openSave();
    expect(note().value).toBe("Kept");
    expect(screen.getByText("This note has unsaved changes. Save will apply them to Favorites.")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await closed();
    await openSave();
    expect(note().value).toBe("");
    expect(mocks.upsertFavorite).not.toHaveBeenCalled();
  });

  it("does not show a kept note for the same passage of another agreement", async () => {
    mocks.user = { id: "reader" };
    const view = renderReader("/agreements/A");
    await documentRendered();
    await openSave();
    type("For A");
    await close();
    view.unmount();
    renderReader("/agreements/B", undefined, undefined, "B");
    await documentRendered();
    await openSave();
    expect(note().value).toBe("");
  });

  it("says nothing about a failed excerpt to the next account", async () => {
    mocks.user = { id: "reader" };
    let fail!: () => void;
    mocks.upsertFavorite.mockReturnValueOnce(new Promise((_, reject) => { fail = () => reject(new Error("offline")); }));
    const view = renderReader("/agreements/A");
    await documentRendered();
    await openSave();
    save();
    view.unmount();
    render(<Toaster />);
    const before = screen.queryAllByText("Couldn’t save the excerpt").length;
    mocks.noteDrafts.paused = true;
    await act(async () => fail());
    expect(screen.queryAllByText("Couldn’t save the excerpt")).toHaveLength(before);
    expect(before).toBe(0);
  });

  it.each(["Typed", ""])("says that a save failed after the person left (note: %j)", async text => {
    mocks.user = { id: "reader" };
    let fail!: () => void;
    mocks.upsertFavorite.mockReturnValueOnce(new Promise((_, reject) => { fail = () => reject(new Error("offline")); }));
    const view = renderReader("/agreements/A");
    await documentRendered();
    await openSave();
    type(text);
    save();
    view.unmount();
    render(<Toaster />);
    await act(async () => fail());
    expect(await screen.findByText("Couldn’t save the excerpt")).toBeTruthy();
    expect(Boolean(screen.queryByText(/Your note is still there/))).toBe(Boolean(text));
    cleanup();
    renderReader("/agreements/A");
    await documentRendered();
    await openSave();
    expect(note().value).toBe(text);
  });

  it("keeps what the person types while an earlier save of the passage is still running", async () => {
    mocks.user = { id: "reader" };
    let finish!: () => void;
    mocks.upsertFavorite.mockImplementationOnce(input => new Promise(resolve => {
      finish = () => {
        mocks.listFavorites.mockResolvedValue([{ ...input, id: "fav", agreement_uuid: "A" }]);
        resolve(savedExcerpt(input));
      };
    }));
    const view = renderReader("/agreements/A");
    await documentRendered();
    await openSave();
    type("First");
    save();
    view.unmount();
    const second = renderReader("/agreements/A");
    await documentRendered();
    await openSave();
    type("First, and more");
    await act(async () => finish());
    // The page closes before it knows that the first save arrived.
    second.unmount();
    renderReader("/agreements/A");
    await screen.findByRole("button", { name: "Saved excerpts (1)" });
    await openSave();
    await waitFor(() => expect(screen.getByRole("textbox")).toHaveProperty("value", "First, and more"));
    fireEvent.click(screen.getByRole("button", { name: "Save note" }));
    await waitFor(() => expect(mocks.patchFavorite).toHaveBeenCalledWith("fav", { note: "First, and more", base_note: "First" }));
  });

  it("knows a passage that another browser saved with other line breaks", async () => {
    mocks.user = { id: "reader" };
    const point = { kind: "paragraph", key: "s53/0" };
    mocks.listFavorites.mockResolvedValue([{
      id: "fav", item_uuid: "phone", agreement_uuid: "A", note: "From the phone", context: { quote: "Access\ntext.", location: {
        region: "body", start: { ...point, offset: 0 }, end: { ...point, offset: 12 },
      } },
    }]);
    renderReader("/agreements/A");
    await screen.findByRole("button", { name: "Saved excerpts (1)" });
    await openSave();
    expect(screen.getByRole("dialog", { name: "Saved excerpt" })).toBeTruthy();
    expect(screen.getByText("From the phone")).toBeTruthy();
  });
});

describe("AgreementReader definition previews", () => {
  it.each([false, true])("uses one tab stop, arrow navigation and keyboard dismissal (mobile=%s)", async mobile => {
    if (mobile) vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query.includes("max-width"), addEventListener: vi.fn(), removeEventListener: vi.fn(),
    }));
    mocks.useReaderIndex.mockReturnValue({
      ...INDEX,
      terms: [...INDEX.terms, {
        id: 2, term: "Buyer", confidence: "high", decls: [{ anchor: { s: "s53", t: 1 }, span: [10, 15] }],
      }],
      uses: { ...INDEX.uses, "s53/1": [[10, 15, 2]] },
    } satisfies ReaderIndex);
    renderReader("/agreements/A");
    const first = await screen.findByRole("button", { name: "Company" });
    const second = screen.getByRole("button", { name: "Buyer" });
    expect(first.tabIndex).toBe(0);
    expect(second.tabIndex).toBe(-1);
    act(() => first.focus());
    expect(fireEvent.keyDown(first, { key: "ArrowRight", shiftKey: true })).toBe(true);
    expect(document.activeElement).toBe(first);
    fireEvent.keyDown(first, { key: "ArrowRight" });
    expect(document.activeElement).toBe(second);
    expect(second.tabIndex).toBe(0);
    expect(first.tabIndex).toBe(-1);
    if (!mobile) {
      // The pointer can already be resting on the keyboard target.
      vi.useFakeTimers();
      try {
        fireEvent.pointerOver(second, { pointerType: "mouse" });
        act(() => { vi.advanceTimersByTime(750); });
      } finally {
        vi.useRealTimers();
      }
      expect(screen.getByRole("dialog", { name: "Buyer" })).toBeTruthy();
      expect(document.activeElement).toBe(second);
    }
    expect(fireEvent.keyDown(second, { key: "Enter" })).toBe(false);
    const card = await screen.findByRole("dialog", { name: "Buyer" });
    expect(within(card).getByRole("button", { name: "Go to definition" })).toBeTruthy();
    await waitFor(() => expect(card.contains(document.activeElement)).toBe(true));
    fireEvent.keyDown(document.activeElement!, { key: "Escape" });
    await waitFor(() => expect(document.activeElement).toBe(second));
    fireEvent.keyDown(second, { key: "ArrowUp" });
    expect(document.activeElement).toBe(first);
    expect(fireEvent.keyDown(first, { key: " " })).toBe(false);
    await screen.findByRole("dialog", { name: "Company" });
  });

  it("returns focus to a tapped term when its sheet closes, without a ring or a scroll", async () => {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query.includes("max-width"), addEventListener: vi.fn(), removeEventListener: vi.fn(),
    }));
    renderReader("/agreements/A");
    const term = await screen.findByRole("button", { name: "Company" });
    const focus = vi.spyOn(term, "focus");
    // A touch browser does not focus the text that is tapped.
    fireEvent.click(term);
    const sheet = await screen.findByRole("dialog", { name: "Company" });
    await waitFor(() => expect(sheet.contains(document.activeElement)).toBe(true));
    fireEvent.click(within(sheet).getByRole("button", { name: "Close" }));
    await waitFor(() => expect(document.activeElement).toBe(term));
    expect(term.getAttribute("style")).toContain("outline");
    expect(focus).toHaveBeenCalledWith({ preventScroll: true });
    // The keyboard shows its ring again, and the term keeps its own tab stop.
    term.blur();
    expect(term.getAttribute("style") ?? "").toBe("");
    expect(term.tabIndex).toBe(0);
  });

  it("keeps term text selectable and restores keyboard access after Find", async () => {
    mocks.user = { id: "reader" };
    storeNewExcerpts();
    renderReader("/agreements/A");
    const term = await screen.findByRole("button", { name: "Company" });
    fireEvent.pointerDown(term, { button: 0 });
    window.getSelection()!.selectAllChildren(term);
    fireEvent.pointerUp(term, { clientX: 200, clientY: 300 });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    fireEvent.click(screen.getByRole("button", { name: "Save excerpt" }));
    await screen.findByRole("button", { name: "Saved excerpts (1)" });
    expect(mocks.upsertFavorite.mock.calls[0][0].context).toMatchObject({
      quote: "Company",
      location: { start: { key: "s52/1", offset: 8 }, end: { key: "s52/1", offset: 15 } },
    });
    fireEvent.keyDown(window, { key: "f", ctrlKey: true });
    const input = await screen.findByRole("searchbox", { name: "Find in agreement" });
    fireEvent.change(input, { target: { value: "Company" } });
    await screen.findByText("1 of 1");
    expect(document.querySelector("mark[data-find-hit]")?.textContent).toBe("Company");
    fireEvent.keyDown(input, { key: "Escape" });
    await waitFor(() => expect(screen.getByRole("button", { name: "Company" }).tabIndex).toBe(0));
  });

  it("ignores passing hovers, waits for a deliberate hover and responds to clicks immediately", async () => {
    renderReader("/agreements/A");
    const term = await screen.findByText("Company");
    vi.useFakeTimers();
    try {
      const advance = (ms: number) => act(() => { vi.advanceTimersByTime(ms); });
      fireEvent.pointerOver(term, { pointerType: "mouse" });
      advance(500);
      expect(term.hasAttribute("data-active")).toBe(false);
      fireEvent.pointerOut(term, { pointerType: "mouse" });
      advance(800);
      expect(term.hasAttribute("data-active")).toBe(false);
      fireEvent.pointerOver(term, { pointerType: "mouse" });
      advance(749);
      expect(term.hasAttribute("data-active")).toBe(false);
      advance(1);
      expect(term.hasAttribute("data-active")).toBe(true);
      fireEvent.pointerOut(term, { pointerType: "mouse" });
      advance(200);
      expect(term.hasAttribute("data-active")).toBe(false);
      fireEvent.click(term);
      expect(term.hasAttribute("data-active")).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("AgreementReader deep links", () => {
  it("keeps the outline destination in the sign-in link for redacted text", async () => {
    mocks.redacted = true;
    const path = "/agreements/A?focusSectionUuid=s53#s5.2(c)";
    renderReader(path, "s53");
    await documentRendered();
    const link = screen.getByRole<HTMLAnchorElement>("link", { name: "Sign in" });
    expect(link.pathname).toBe("/login");
    expect(new URL(link.href).searchParams.get("next")).toBe(path);
  });

  function enterReader({ replace = false, hash = "", focus, excerpt }: {
    replace?: boolean;
    hash?: string;
    focus?: string;
    excerpt?: string;
  }) {
    window.scrollY = 350;
    render(
      <MemoryRouter initialEntries={["/search?mode=transactions"]}>
        <QueryClientProvider client={new QueryClient()}>
          <main id="main-content" tabIndex={-1}>
            <Routes>
              <Route path="/search" element={
                <Navigate to={`/agreements/A${hash}`} replace={replace} state={{ readerExcerpt: excerpt }} />
              } />
              <Route path="/agreements/A" element={<AgreementReader agreementUuid="A" focusSectionUuid={focus} />} />
            </Routes>
          </main>
        </QueryClientProvider>
      </MemoryRouter>,
    );
  }

  it.each([true, false])("opens an untargeted deal at the top and focuses main (replace=%s)", async (replace) => {
    enterReader({ replace });
    await documentRendered();
    expect(scrollTo).toHaveBeenCalledExactlyOnceWith({ top: 0, left: 0, behavior: "instant" });
    expect(document.activeElement).toBe(screen.getByRole("main"));
  });

  it("leaves an untargeted history arrival to the browser", async () => {
    window.scrollY = 350;
    renderReader("/agreements/A");
    await documentRendered();
    expect(scrollTo).not.toHaveBeenCalled();
  });

  it("does not reset scroll while waiting for a saved excerpt", async () => {
    enterReader({ excerpt: "8" });
    await documentRendered();
    expect(scrollTo).not.toHaveBeenCalled();
  });

  it("leaves a targeted arrival to the section jump", async () => {
    enterReader({ focus: "s53" });
    await documentRendered();
    await waitFor(() => expect(scrollTops()).toEqual([350 + TOPS.s53 - LANDING_OFFSET]));
  });

  it.each([
    { replace: true, focus: "s53" },
    { replace: false, focus: "s53" },
    { replace: false, focus: undefined },
  ])("follows the arrival hash (replace=$replace, focus=$focus)", async ({ replace, focus }) => {
    enterReader({ replace, hash: "#s5.2(c)", focus });
    await documentRendered();
    await waitFor(() => expect(scrollTops()).toContain(350 + TOPS["s52/1"] - LANDING_OFFSET));
    await act(() => new Promise<void>((resolve) => requestAnimationFrame(() => resolve())));
    expect(scrollTops()).toEqual([350 + TOPS["s52/1"] - LANDING_OFFSET]);
  });

  it("does not reserve space for the site navigation when the reader pins at zero", async () => {
    const css = document.createElement("style");
    css.textContent = "header { top: 0px; }";
    document.head.append(css);
    try {
      renderReader("/agreements/A", "s53");
      await documentRendered();
      await waitFor(() => expect(scrollTops()).toContain(TOPS.s53 - 48 - 28));
    } finally {
      css.remove();
    }
  });

  it("lands a section inside the visible part of a zoomed page", async () => {
    vi.stubGlobal("visualViewport", { offsetTop: 250, height: 300 });
    renderReader("/agreements/A", "s53");
    await documentRendered();
    await waitFor(() => expect(scrollTops().length).toBeGreaterThan(0));
    const landing = TOPS.s53 - scrollTops().at(-1)!;
    expect(landing).toBeGreaterThan(250);
    expect(landing).toBeLessThan(550);
  });

  it("keeps a copied cross-reference ahead of the original search focus", async () => {
    renderReader("/agreements/A#s5.2(c)", "s53");
    await documentRendered();
    await waitFor(() => expect(scrollTops()).toContain(TOPS["s52/1"] - LANDING_OFFSET));
    await act(() => new Promise<void>((resolve) => requestAnimationFrame(() => resolve())));
    expect(scrollTops().at(-1)).toBe(TOPS["s52/1"] - LANDING_OFFSET);
  });

  it("restores a saved position instead of resetting to the original search focus", async () => {
    renderReader({ pathname: "/agreements/A", state: { readerY: 640 } }, "s53");
    await documentRendered();
    await waitFor(() => expect(scrollTops()).toContain(640));
    await act(() => new Promise<void>((resolve) => requestAnimationFrame(() => resolve())));
    expect(scrollTops().at(-1)).toBe(640);
  });

  const MISSING = "This section is no longer in this agreement.";

  it.each([
    { name: "an outline id", entry: "/agreements/A#s9.9", focus: undefined, message: true },
    { name: "an outline id, with a focus", entry: "/agreements/A#x-exhibit-q", focus: "s53", message: true },
    { name: "a hash that is no outline id", entry: "/agreements/A#main-content", focus: undefined, message: false },
    { name: "an old focus", entry: "/agreements/A", focus: "gone", message: true },
    { name: "an old focus, with a good hash", entry: "/agreements/A#s5.2(c)", focus: "gone", message: false },
    { name: "an old focus of a saved place", entry: { pathname: "/agreements/A", state: { readerY: 640 } }, focus: "gone", message: false },
    { name: "a section that has no heading", entry: "/agreements/A", focus: "unheaded", message: false },
  ])("says when a link names a section that is gone: $name", async ({ entry, focus, message }) => {
    mocks.sections = [{ section_uuid: "unheaded", standard_id: [], article_order: 1, section_order: 9 }];
    // An earlier test can leave its toast open.
    const { result } = renderHook(() => useToast());
    act(() => result.current.dismiss());
    renderReader(entry, focus);
    await documentRendered();
    const said = () => result.current.toasts.some(({ open, title }) => open && title === MISSING);
    if (message) await waitFor(() => expect(said()).toBe(true));
    else {
      await act(() => new Promise<void>((resolve) => setTimeout(resolve, 50)));
      expect(said()).toBe(false);
    }
  });

  it("opens the agreement at the top when a link names a section that is gone", async () => {
    mocks.sections = [{ section_uuid: "s53", standard_id: [], article_order: 1, section_order: 9 }];
    enterReader({ focus: "gone" });
    await documentRendered();
    await waitFor(() => expect(scrollTo).toHaveBeenCalledExactlyOnceWith({ top: 0, left: 0, behavior: "instant" }));
  });

  it("falls back to the search focus for an unknown fragment", async () => {
    renderReader("/agreements/A#unknown", "s53");
    await documentRendered();
    await waitFor(() => expect(scrollTops()).toContain(TOPS.s53 - LANDING_OFFSET));
  });

  it("opens at the outline id in the URL hash, instantly, and flashes the paragraph", async () => {
    renderReader("/agreements/A#s5.2(c)");
    await documentRendered();
    await waitFor(() =>
      expect(scrollTo).toHaveBeenCalledWith({ top: TOPS["s52/1"] - LANDING_OFFSET, behavior: "auto" }),
    );
    expect(document.querySelector('[data-anchor="s52/1"]')?.classList.contains("reader-flash")).toBe(
      true,
    );
  });

  it.each(["s53", "S53"])("scrolls to focus %s and marks it as the current match", async (focus) => {
    renderReader("/agreements/A", focus);
    await documentRendered();
    await waitFor(() =>
      expect(scrollTo).toHaveBeenCalledWith({ top: TOPS.s53 - LANDING_OFFSET, behavior: "auto" }),
    );
    expect(screen.getByRole("region", { name: "Search matches in this agreement" }).textContent).toContain(
      "§5.3",
    );
  });

  it("restores the saved scroll position of a history entry", async () => {
    renderReader({ pathname: "/agreements/A", state: { readerY: 640 } });
    await documentRendered();
    await waitFor(() => expect(scrollTo).toHaveBeenCalledWith({ top: 640 }));
  });

  it("requests the smart-reader index for the agreement and its focus", async () => {
    renderReader("/agreements/A", "s53");
    await documentRendered();
    expect(mocks.useReaderIndex.mock.calls[0]?.slice(0, 2)).toEqual(["A", "s53"]);
  });
});

describe("AgreementReader cross-references", () => {
  it("restores the citing link's viewport offset when an earlier section expands", async () => {
    mocks.useReaderIndex.mockReturnValue({
      ...INDEX,
      xrefs: [...INDEX.xrefs, {
        at: { s: "s53", t: 1 }, span: [0, 15], text: "Notice to Buyer",
        status: "resolved", target: "s1.1",
      }],
    });
    renderReader("/agreements/A");
    await documentRendered();
    const first = document.querySelector<HTMLElement>('[data-section-uuid="s1"]')!;
    fireEvent.click(within(first).getByRole("button", { name: "Collapse section" }));
    const expanded = () => !!first.querySelector('[data-anchor="s1/0"]');
    expect(expanded()).toBe(false);
    const link = document.querySelector<HTMLElement>('[data-xref-index="1"]')!;
    window.scrollY = 700;
    vi.spyOn(link, "getBoundingClientRect").mockImplementation(
      () => new DOMRect(0, 900 + (expanded() ? 3200 : 0) - window.scrollY, 100, 20),
    );
    fireEvent.click(link);
    await waitFor(() => expect(expanded()).toBe(true));
    window.scrollY = 100;
    scrollTo.mockImplementation(({ top }: ScrollToOptions) => { window.scrollY = top ?? 0; });
    vi.useFakeTimers();
    try {
      fireEvent.click(screen.getByRole("button", { name: "Back to Section 5.3" }));
      await act(async () => {});
      expect(seen.location?.hash).toBe("");
      // Native history restores its old absolute offset after the POP handler.
      window.scrollY = 700;
      await act(async () => { await vi.advanceTimersByTimeAsync(32); });
      expect(link.getBoundingClientRect().top).toBe(200);
    } finally {
      vi.useRealTimers();
    }
  });

  it("cancels a pending jump into a collapsed target when going Back immediately", async () => {
    renderReader("/agreements/A");
    await documentRendered();
    const target = document.querySelector<HTMLElement>('[data-section-uuid="s52"]')!;
    fireEvent.click(within(target).getByRole("button", { name: "Collapse section" }));
    expect(target.querySelector('[data-anchor="s52/1"]')).toBeNull();
    window.scrollY = 300;
    vi.useFakeTimers();
    try {
      fireEvent.click(document.querySelector('[data-xref-index="0"]')!);
      await act(async () => {});
      fireEvent.click(screen.getByRole("button", { name: "Back to Section 1.1" }));
      await act(async () => { await vi.advanceTimersByTimeAsync(600); });
      expect(seen.location?.hash).toBe("");
      expect(scrollTops().at(-1)).toBe(300);
    } finally {
      vi.useRealTimers();
    }
  });

  it("returns to the citing paragraph when active Find has replaced the inline links", async () => {
    renderReader("/agreements/A");
    await documentRendered();
    window.scrollY = 300;
    fireEvent.click(document.querySelector('[data-xref-index="0"]')!);
    fireEvent.keyDown(window, { key: "f", ctrlKey: true });
    const input = await screen.findByRole("searchbox", { name: "Find in agreement" });
    fireEvent.change(input, { target: { value: "meanings" } });
    await waitFor(() => expect(document.querySelector('[data-xref-index="0"]')).toBeNull());
    const paragraph = document.querySelector<HTMLElement>('[data-anchor="s1/0"]')!;
    vi.spyOn(paragraph, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 1300, 100, 20));
    fireEvent.click(screen.getByRole("button", { name: "Back to Section 1.1" }));
    await waitFor(() => expect(scrollTo).toHaveBeenCalledWith({ top: 1600 }));
  });

  it("moves keyboard focus to the linked subsection without adding a tab stop", async () => {
    renderReader("/agreements/A");
    await documentRendered();
    const link = document.querySelector<HTMLElement>('[data-xref-index="0"]')!;
    await act(async () => link.focus());
    expect(document.activeElement).toBe(link);
    fireEvent.click(link, { detail: 0 });
    await waitFor(() => expect(seen.location?.hash).toBe("#s5.2(c)"));
    await waitFor(() => expect(document.activeElement?.getAttribute("data-anchor")).toBe("s52/1"));
    expect(document.activeElement?.getAttribute("tabindex")).toBe("-1");
    const back = screen.getByRole("button", { name: "Back to Section 1.1" });
    await act(async () => back.focus());
    fireEvent.click(back, { detail: 0 });
    await waitFor(() => expect(document.activeElement === link).toBe(true));
  });

  it("follows a printed table of contents link to the section itself", async () => {
    mocks.withToc = true;
    renderReader("/agreements/A");
    await documentRendered();
    const link = document.querySelector<HTMLElement>('[data-outline-id="s5.2"]')!;
    await act(async () => link.focus());
    fireEvent.click(link, { detail: 0 });
    await waitFor(() => expect(document.activeElement?.getAttribute("data-section-uuid")).toBe("s52"));
    const other = document.querySelector<HTMLElement>('[data-xref-index="0"]')!;
    await act(async () => other.focus());
    fireEvent.click(screen.getByRole("button", { name: "Back to Table of contents" }));
    await waitFor(() => expect(seen.location?.hash).toBe(""));
    expect(document.activeElement === other).toBe(true);
  });

  it("pushes a history entry for the target, and Back returns to the citing text", async () => {
    renderReader("/agreements/A");
    await documentRendered();
    const link = await waitFor(() => {
      const element = document.querySelector('[data-xref-index="0"]');
      expect(element).not.toBeNull();
      return element as HTMLElement;
    });
    window.scrollY = 300;
    fireEvent.click(link);

    expect(seen.location?.hash).toBe("#s5.2(c)");
    expect(seen.location?.state).toEqual({ readerJump: "s5.2(c)", readerBack: "Section 1.1" });
    await waitFor(() =>
      expect(scrollTo).toHaveBeenCalledWith({
        top: 300 + TOPS["s52/1"] - LANDING_OFFSET,
        behavior: "smooth",
      }),
    );
    expect(scrollTops()).not.toContain(0);

    scrollTo.mockClear();
    fireEvent.click(screen.getByRole("button", { name: "Back to Section 1.1" }));
    await waitFor(() => expect(seen.location?.hash).toBe(""));
    expect(seen.location?.state).toMatchObject({ readerY: 300 });
    await waitFor(() => expect(scrollTo).toHaveBeenCalledWith({ top: 300 }));
    expect(screen.queryByRole("button", { name: /^Back to/ })).toBeNull();
  });
});

describe("AgreementReader saved positions", () => {
  /** Like the page: rects follow the scroll, and a link sits below its paragraph's top. */
  function layOut(extra: Record<string, number> = {}) {
    const tops: Record<string, number> = { ...TOPS, "s1/0": 260, "s52/0": 940, "s53/0": 1540, "s53/1": 1580, "s53/2": 1620, ...extra };
    vi.mocked(HTMLElement.prototype.getBoundingClientRect).mockImplementation(function (this: HTMLElement) {
      if (this.tagName === "HEADER") return new DOMRect(0, 64, 100, 48);
      const block = this.closest("[data-anchor],[data-section-uuid]");
      const key = block?.getAttribute("data-anchor") ?? block?.getAttribute("data-section-uuid") ?? "";
      return new DOMRect(0, (tops[key] ?? 0) + (this === block ? 0 : 7) - window.scrollY, 100, 10);
    });
    scrollTo.mockImplementation(({ top }: ScrollToOptions) => {
      window.scrollY = top ?? 0;
      window.dispatchEvent(new Event("scroll"));
    });
    return tops;
  }

  const toBuyer = {
    at: { s: "s53", t: 1 }, span: [0, 15], text: "Notice to Buyer", status: "resolved", target: "s1.1",
  } satisfies ReaderIndex["xrefs"][number];
  const linkTo = (text: string) =>
    Array.from(document.querySelectorAll<HTMLElement>(".reader-xref")).find(link => link.textContent === text)!;
  const scrollBy = (y: number) => {
    window.scrollY = y;
    fireEvent.scroll(window);
  };
  const settle = (ms = 350) => act(() => new Promise<void>(resolve => { setTimeout(resolve, ms); }));

  it("goes Back to the citing link when a sign-in changes the reader index", async () => {
    const tops = layOut();
    // A signed-out reader gets fewer links, so the same link moves in the list.
    mocks.useReaderIndex.mockReturnValue({ ...INDEX, xrefs: [toBuyer] });
    const { rerenderWithFocus } = renderReader("/agreements/A");
    await documentRendered();
    scrollBy(1500);
    fireEvent.click(linkTo("Notice to Buyer"));
    mocks.useReaderIndex.mockReturnValue({ ...INDEX, xrefs: [...INDEX.xrefs, toBuyer] });
    rerenderWithFocus();
    await waitFor(() => expect(linkTo("Section 5.2")).toBeTruthy());
    // Other text above it reflowed as well.
    tops["s53/1"] += 400;
    fireEvent.click(screen.getByRole("button", { name: "Back to Section 5.3" }));
    await waitFor(() => expect(window.scrollY).toBe(1900));
  });

  it("uses only the paragraph of an entry that saved a link's old number", async () => {
    layOut();
    mocks.useReaderIndex.mockReturnValue({ ...INDEX, xrefs: [...INDEX.xrefs, toBuyer] });
    renderReader({
      pathname: "/agreements/A",
      state: { readerY: 9000, readerSource: { kind: "xref", id: "0", top: 100, anchor: "s53/1" } },
    });
    await documentRendered();
    // 1580 is the paragraph and 7 the first line in it.
    await waitFor(() => expect(window.scrollY).toBe(1580 + 7 - 100));
  });

  it("reads the state of an older entry once, not on every render", () => {
    const state = { readerY: 9000, readerSource: { kind: "xref", id: "0", top: 100, anchor: "s53/1" } };
    const none = () => null;
    const options = {
      overlay: null, docReady: false, focusSectionUuid: undefined, jumpToOutline: () => false,
      scrollToTextAnchor: none, restorePosition: none, currentPosition: none, holdsFocus: () => false, focusMissing: false, servedPlaceRef: { current: null },
    };
    const { result, rerender } = renderHook(() => useReaderHistory(options), {
      wrapper: ({ children }) => (
        <MemoryRouter initialEntries={[{ pathname: "/agreements/A", state }]}>{children}</MemoryRouter>
      ),
    });
    const first = result.current;
    expect(first.historyState?.readerPlace?.top).toBe(100);
    rerender();
    expect(result.current.historyState).toBe(first.historyState);
    expect(result.current.followXref).toBe(first.followXref);
  });

  it("waits for no link: the words place it before the reader index loads", async () => {
    layOut();
    vi.spyOn(document, "createRange").mockImplementation(() => {
      const range = new Range();
      range.getClientRects = () => Object.assign(
        [new DOMRect(0, 1580 + 30 + range.startOffset - window.scrollY, 5, 10)], { item: () => null });
      return range;
    });
    mocks.useReaderIndex.mockReturnValue(null);
    renderReader({
      pathname: "/agreements/A",
      state: { readerY: 9000, readerPlace: { at: { kind: "paragraph", key: "s53/1", offset: 17 }, top: 100 } },
    });
    await documentRendered();
    await waitFor(() => expect(window.scrollY).toBe(1580 + 30 + 17 - 100));
  });

  it("opens a section folded after the jump, and focuses the citing link", async () => {
    layOut();
    mocks.useReaderIndex.mockReturnValue({ ...INDEX, xrefs: [...INDEX.xrefs, toBuyer] });
    renderReader("/agreements/A");
    await documentRendered();
    scrollBy(1500);
    act(() => linkTo("Notice to Buyer").focus());
    fireEvent.click(linkTo("Notice to Buyer"));
    await waitFor(() => expect(window.scrollY).toBe(TOPS.s1 - LANDING_OFFSET));
    const article = document.querySelector<HTMLElement>('[data-section-uuid="a5"]')!;
    fireEvent.click(within(article).getAllByRole("button", { name: "Collapse section" })[0]);
    expect(linkTo("Notice to Buyer")).toBeUndefined();
    const back = screen.getByRole("button", { name: "Back to Section 5.3" });
    act(() => back.focus());
    fireEvent.click(back);
    await waitFor(() => expect(window.scrollY).toBe(1500));
    expect(document.activeElement).toBe(linkTo("Notice to Buyer"));
  });

  it("keeps the place when a sign-in or sign-out replaces the text", async () => {
    layOut();
    const { rerenderWithFocus } = renderReader("/agreements/A", "s1");
    await documentRendered();
    await waitFor(() => expect(window.scrollY).toBe(TOPS.s1 - LANDING_OFFSET));
    scrollBy(1500);
    await settle();
    mocks.loading = true;
    rerenderWithFocus("s1");
    scrollBy(0);
    mocks.loading = false;
    rerenderWithFocus("s1");
    await documentRendered();
    await settle();
    expect(window.scrollY).toBe(1500);
  });

  describe("in the browser's history", () => {
    const page = (focus = "s1") => (
      <BrowserRouter>
        <QueryClientProvider client={new QueryClient()}>
          <AgreementReader agreementUuid="A" focusSectionUuid={focus} />
        </QueryClientProvider>
      </BrowserRouter>
    );
    beforeEach(() => window.history.replaceState(null, "", "/agreements/A?focusSectionUuid=s1"));
    afterEach(() => window.history.replaceState(null, "", "/"));

    it("opens a section link at the section, then keeps the reader's place across reloads", async () => {
      const tops = layOut();
      const first = render(page());
      await documentRendered();
      await waitFor(() => expect(window.scrollY).toBe(TOPS.s1 - LANDING_OFFSET));
      scrollBy(1500);
      await settle();
      expect(JSON.stringify(window.history.state)).not.toContain("Notice");
      first.unmount();

      // Text above the place can take another height on the next visit.
      window.scrollY = 0;
      for (const key of ["s53", "s53/0", "s53/1", "s53/2"]) tops[key] += 300;
      render(page());
      await documentRendered();
      await settle();
      expect(window.scrollY).toBe(1800);
    });

    it("opens the section again when the same link loads the page again", async () => {
      layOut();
      const { now } = performance;
      /** Load the page in document `timeOrigin`, return where it opens, and leave it at 1500. */
      const visit = async (type: string, timeOrigin: number, leaveAt: number | null = 1500) => {
        vi.stubGlobal("performance", { now: now.bind(performance), timeOrigin, getEntriesByType: () => [{ type }] });
        window.scrollY = 0;
        const linked = new URLSearchParams(window.location.search).get("focusSectionUuid");
        const view = render(page(linked ?? ""));
        await documentRendered();
        await settle();
        const y = window.scrollY;
        if (leaveAt !== null) scrollBy(leaveAt);
        fireEvent(window, new Event("pagehide"));
        view.unmount();
        vi.unstubAllGlobals();
        vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
        return y;
      };
      const section = TOPS.s1 - LANDING_OFFSET;
      expect(await visit("navigate", 1)).toBe(section);
      // Back inside the app: this document saved the place itself.
      expect(await visit("navigate", 1)).toBe(1500);
      expect(await visit("reload", 2)).toBe(1500);
      expect(await visit("back_forward", 3)).toBe(1500);
      expect(await visit("navigate", 4)).toBe(section);
      window.history.replaceState(window.history.state, "", "/agreements/A?focusSectionUuid=s1#s5.2(c)");
      expect(await visit("navigate", 5)).toBe(TOPS["s52/1"] - LANDING_OFFSET);
      window.history.replaceState(window.history.state, "", "/agreements/A");
      expect(await visit("navigate", 6, null)).toBe(0);
      expect(await visit("reload", 7)).toBe(0);
    });

    it("returns to the citing link again and again, until the reader moves away", async () => {
      layOut();
      mocks.useReaderIndex.mockReturnValue({ ...INDEX, xrefs: [...INDEX.xrefs, toBuyer] });
      const first = render(page());
      await documentRendered();
      await settle();
      scrollBy(1500);
      act(() => linkTo("Notice to Buyer").focus());
      fireEvent.click(linkTo("Notice to Buyer"));
      const saved = () => window.history.state.usr.readerPlace.at;
      const link = { kind: "paragraph", key: "s53/1", offset: 0 };
      const goBack = async () => {
        await settle();
        const back = screen.getByRole("button", { name: "Back to Section 5.3" });
        act(() => back.focus());
        fireEvent.click(back);
        await waitFor(() => expect(window.scrollY).toBe(1500));
        await settle(1100);
        expect(document.activeElement).toBe(linkTo("Notice to Buyer"));
        expect(saved()).toEqual(link);
      };
      for (let i = 0; i < 2; i++) {
        await goBack();
        act(() => window.history.forward());
        await waitFor(() => expect(window.location.hash).toBe("#s1.1"));
      }
      await goBack();
      first.unmount();

      window.scrollY = 0;
      render(page());
      await documentRendered();
      await waitFor(() => expect(window.scrollY).toBe(1500));
      await settle(1100);
      expect(saved()).toEqual(link);
      scrollBy(1000);
      await settle(1100);
      expect(saved()).not.toEqual(link);
    }, 15_000);

    it("saves the last scroll when the page is hidden or a link is clicked", async () => {
      layOut();
      render(page());
      await documentRendered();
      await settle();
      scrollBy(1500);
      fireEvent(document, new Event("visibilitychange"));
      expect(window.history.state.usr.readerY).toBe(1500);
      scrollBy(1400);
      fireEvent.click(document.body);
      expect(window.history.state.usr.readerY).toBe(1400);
    });

    it("saves the place a jump lands on, on the entry of the jump", async () => {
      layOut();
      render(page());
      await documentRendered();
      await settle();
      fireEvent.click(linkTo("Section 5.2"));
      await settle(1100);
      expect(window.location.hash).toBe("#s5.2(c)");
      expect(window.history.state.usr).toMatchObject({ readerJump: "s5.2(c)", readerY: TOPS["s52/1"] - LANDING_OFFSET });
    });

    it("saves rarely while scroll keys or buttons are held, and at once before the reader leaves", async () => {
      layOut();
      render(page());
      await documentRendered();
      await settle();
      vi.useFakeTimers();
      try {
        vi.advanceTimersByTime(60_000);
        const write = vi.spyOn(window.history, "replaceState");
        const step = (y: number, act: () => void) => {
          scrollBy(y);
          act();
          vi.advanceTimersByTime(33);
        };
        for (let i = 0; i < 900; i++) step(200 + i, () => fireEvent.keyDown(document.body, { key: "ArrowDown", repeat: i > 0 }));
        expect(write.mock.calls.length).toBeLessThanOrEqual(1);

        // Pauses let each wait run out, and a held Enter clicks its button again and again.
        write.mockClear();
        for (let i = 0; i < 90; i++) step(200 + i, () => vi.advanceTimersByTime(300));
        for (let i = 0; i < 90; i++) step(200 + i, () => fireEvent.click(document.body));
        expect(write.mock.calls.length).toBeLessThanOrEqual(40);

        vi.advanceTimersByTime(60_000);
        for (const leave of [
          () => fireEvent.click(document.body),
          () => fireEvent.keyDown(document.body, { key: "Enter" }),
          () => fireEvent.keyDown(document.body, { key: "ArrowLeft", altKey: true }),
          () => fireEvent.keyDown(document.body, { key: "r", metaKey: true }),
          () => fireEvent.keyDown(document.body, { key: "F5" }),
          () => fireEvent.mouseLeave(document.documentElement),
          () => fireEvent(window, new Event("pagehide")),
          () => fireEvent(document, new Event("visibilitychange")),
        ]) {
          scrollBy(window.scrollY + 10);
          leave();
          expect(window.history.state.usr.readerY).toBe(window.scrollY);
        }
      } finally {
        vi.useRealTimers();
      }
    });

    it("still follows a cross-reference when the browser refuses to write history", async () => {
      layOut();
      render(page());
      await documentRendered();
      await settle();
      const refuse = () => { throw new DOMException("More than 100 times per 30 seconds", "SecurityError"); };
      const refused = vi.spyOn(window.history, "replaceState").mockImplementation(refuse);
      const pushed = vi.spyOn(window.history, "pushState").mockImplementation(refuse);
      scrollBy(1500);
      fireEvent.click(linkTo("Section 5.2"));
      await waitFor(() => expect(window.scrollY).toBe(TOPS["s52/1"] - LANDING_OFFSET));
      expect(refused).toHaveBeenCalled();
      refused.mockRestore();
      pushed.mockRestore();
    });

    it("never writes to the entry of another page", async () => {
      layOut();
      render(page());
      await documentRendered();
      await settle();
      scrollBy(1500);
      const next = { key: "next", idx: 1, usr: null };
      window.history.pushState(next, "", "/taxonomy");
      await settle();
      expect(window.history.state).toEqual(next);
    });
  });
});

describe("AgreementReader focus after a jump", () => {
  const place = () => {
    const element = document.activeElement!;
    return element.getAttribute("data-anchor") ?? element.getAttribute("data-section-uuid");
  };
  const defined = {
    ...INDEX,
    terms: [{
      ...INDEX.terms[0],
      decls: [{ kind: "inline", form: "x", anchor: { s: "s53", t: 0 }, span: [0, 6], in: "Section 5.3", as: "Access" }],
    }],
  } as unknown as ReaderIndex;

  it("follows a jump from Contents", async () => {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query.includes("min-width"), addEventListener: vi.fn(), removeEventListener: vi.fn(),
    }));
    renderReader("/agreements/A", "s1");
    await documentRendered();
    const panel = within(screen.getByRole("complementary", { name: "Contents" }));
    fireEvent.click(await panel.findByRole("button", { name: "Expand ARTICLE V COVENANTS" }));
    const button = panel.getByRole("button", { name: "Go to section: Section 5.3 Access" });
    act(() => button.focus());
    fireEvent.click(button);
    expect(place()).toBe("s53");
    fireEvent.click(panel.getByRole("button", { name: "Go to section: Body" }));
    expect(document.activeElement?.id).toBe("agreement-region-body");
  });

  it("follows a deep link, unless the reader has moved to a control", async () => {
    renderReader("/agreements/A", "s53");
    await waitFor(() => expect(place()).toBe("s53"));
    cleanup();

    mocks.loading = true;
    const { rerenderWithFocus } = renderReader("/agreements/A", "s53");
    const control = document.body.appendChild(document.createElement("button"));
    act(() => control.focus());
    scrollTo.mockClear();
    mocks.loading = false;
    rerenderWithFocus("s53");
    await documentRendered();
    await waitFor(() => expect(scrollTops()).toContain(TOPS.s53 - LANDING_OFFSET));
    expect(document.activeElement).toBe(control);
    control.remove();
  });

  it("lets the hash take focus from the section the text was opened around", async () => {
    mocks.useReaderIndex.mockReturnValue(null);
    const { rerenderWithFocus } = renderReader("/agreements/A#s5.2(c)", "s53");
    await waitFor(() => expect(place()).toBe("s53"));
    mocks.useReaderIndex.mockReturnValue(INDEX);
    rerenderWithFocus("s53");
    await waitFor(() => expect(place()).toBe("s52/1"));
  });

  it("keeps focus on the match controls", async () => {
    mocks.matches = { sectionUuids: ["s52", "s53"] };
    renderReader("/agreements/A", "s52", "/search?standard_id=x");
    await documentRendered();
    await waitFor(() => expect(place()).toBe("s52"));
    const next = screen.getByRole("button", { name: "Next matched section" });
    act(() => next.focus());
    fireEvent.click(next);
    expect(scrollTops().at(-1)).toBe(TOPS.s53 - LANDING_OFFSET);
    expect(document.activeElement).toBe(next);
  });

  it.each([false, true])("adds a history step for Go to definition, and Back returns to the term (mobile=%s)", async mobile => {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: mobile && query.includes("max-width"), addEventListener: vi.fn(), removeEventListener: vi.fn(),
    }));
    mocks.useReaderIndex.mockReturnValue(defined);
    renderReader("/agreements/A");
    await documentRendered();
    window.scrollY = 300;
    const term = screen.getByRole("button", { name: "Company" });
    act(() => term.focus());
    fireEvent.keyDown(term, { key: "Enter" });
    const go = await screen.findByRole("button", { name: "Go to definition" });
    act(() => go.focus());
    fireEvent.click(go);
    await waitFor(() => expect(place()).toBe("s53/0"));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Company" })).toBeNull());
    expect(place()).toBe("s53/0");
    expect(seen.location?.hash).toBe("#s5.3");
    const back = screen.getByRole("button", { name: "Back to Section 5.2(c)" });
    act(() => back.focus());
    fireEvent.click(back);
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("button", { name: "Company" })));
    expect(seen.location?.hash).toBe("");
    expect(scrollTops().at(-1)).toBe(300);
  });

  it.each(["/agreements/A", "/agreements/A#s5.2(c)"])("reports an old focus only for the link itself (%s)", async (entry) => {
    const { result } = renderHook(() => useToast());
    act(() => result.current.dismiss());
    mocks.sections = [{ section_uuid: "s53", standard_id: [], article_order: 1, section_order: 9 }];
    const [term] = defined.terms;
    mocks.useReaderIndex.mockReturnValue({
      ...defined, terms: [{ ...term, decls: [{ ...term.decls[0], as: "NOW, T", anchor: { s: "frontMatter", t: 0 }, in: "frontMatter" }] }],
    });
    renderReader(entry, "gone");
    await documentRendered();
    const missing = () => result.current.toasts.filter(({ open, title }) => open && title === "This section is no longer in this agreement.");
    if (!entry.includes("#")) await waitFor(() => expect(missing()).toHaveLength(1));
    act(() => result.current.dismiss());
    const button = screen.getByRole("button", { name: "Company" });
    act(() => button.focus());
    fireEvent.keyDown(button, { key: "Enter" });
    fireEvent.click(await screen.findByRole("button", { name: "Go to definition" }));
    await waitFor(() => expect(place()).toBe("frontMatter/0"));
    expect(seen.location?.hash).toBe("");
    expect(missing()).toEqual([]);
  });

  it("returns focus to More options when Deal details closes on a phone", async () => {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query.includes("max-width"), addEventListener: vi.fn(), removeEventListener: vi.fn(),
    }));
    renderReader("/agreements/A");
    await documentRendered();
    const options = screen.getByRole("button", { name: "More options" });
    act(() => options.focus());
    fireEvent.keyDown(options, { key: "Enter" });
    fireEvent.click(await screen.findByRole("menuitem", { name: "Deal details" }));
    const sheet = await screen.findByRole("dialog", { name: "Deal details" });
    fireEvent.click(within(sheet).getByRole("button", { name: "Close" }));
    await waitFor(() => expect(document.activeElement).toBe(options));
  });

  it("returns focus to the passage, or its pin, when Save excerpt closes", async () => {
    mocks.user = { id: "reader" };
    renderReader("/agreements/A");
    await documentRendered();
    selectReaderText();
    await screen.findByRole("dialog", { name: "Selected text" });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    fireEvent.keyDown(await screen.findByRole("dialog", { name: "Save excerpt" }), { key: "Escape" });
    await waitFor(() => expect(place()).toBe("s53/0"));

    selectReaderText();
    fireEvent.click(await screen.findByRole("button", { name: "Pin to top" }));
    const pin = screen.getByRole("button", { name: "Save pinned excerpt" });
    fireEvent.click(pin);
    fireEvent.keyDown(await screen.findByRole("dialog", { name: "Save excerpt" }), { key: "Escape" });
    await waitFor(() => expect(document.activeElement).toBe(pin));
  });

  it("names the section actions of a touch screen", async () => {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query === "(hover: none)", addEventListener: vi.fn(), removeEventListener: vi.fn(),
    }));
    renderReader("/agreements/A");
    await documentRendered();
    fireEvent.click(screen.getByRole("button", { name: "Actions for Section 1.1 Definitions" }));
    expect(await screen.findByRole("dialog", { name: "Actions for Section 1.1 Definitions" })).toBeTruthy();
  });

  // jsdom has no layout. At 320 px in a browser the name went from 28 px to 94 px.
  it("slims the header's icon buttons on the narrowest phones, where the name had no room", async () => {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query.includes("max-width"), addEventListener: vi.fn(), removeEventListener: vi.fn(),
    }));
    renderReader("/agreements/A");
    await documentRendered();
    for (const [role, name] of [
      ["link", "Search"], ["button", "Find in agreement"], ["button", "Contents"], ["button", "More options"],
    ]) {
      expect(screen.getByRole(role, { name }).classList).toContain("max-[359px]:w-8");
    }
  });
});

describe("AgreementReader match stepping", () => {
  it.each(["s53", undefined])("retries the first page of matches with focus %s", async (focus) => {
    mocks.matchStatus = "error";
    const { rerenderWithFocus } = renderReader("/agreements/A", focus, "/search?standard_id=x");
    await documentRendered();
    const strip = screen.getByRole("region", { name: "Search matches in this agreement" });
    expect(strip.textContent).toContain("Couldn’t load matches");
    const retry = within(strip).getByRole("button", { name: "Retry loading matches" });
    retry.focus();
    fireEvent.click(retry);
    expect(mocks.refetchMatches).toHaveBeenCalledOnce();
    expect(mocks.fetchNextPage).not.toHaveBeenCalled();

    mocks.matchStatus = "loading";
    rerenderWithFocus(focus);
    expect(strip.textContent).toContain("Loading matches");
    expect(document.activeElement).toBe(retry);
    fireEvent.click(retry);
    expect(mocks.refetchMatches).toHaveBeenCalledOnce();

    mocks.matchStatus = "idle";
    mocks.matches = { sectionUuids: ["s53", "s1"] };
    rerenderWithFocus(focus);
    expect(strip.textContent).toContain(focus ? "2 of 2" : "2 sections");
    expect(document.activeElement).toBe(within(strip).getByRole("button", { name: "Next matched section" }));
  });

  it("carries a phrase across a live cross-reference before the scoped search finishes", async () => {
    renderReader("/agreements/A", "s1", "/search?q=used+in+Section+5.2+terms");
    await documentRendered();
    const marks = Array.from(document.querySelectorAll("mark.search-hit"));
    expect(marks.map((mark) => mark.textContent).join("")).toBe("used in Section 5.2, terms");
    const link = document.querySelector('[data-xref-index="0"]');
    expect(link?.textContent).toBe("Section 5.2");
    expect(link?.contains(marks[1])).toBe(true);
    expect(document.querySelectorAll("mark[data-find-hit]")).toHaveLength(0);
    fireEvent.click(marks[1]);
    expect(seen.location?.hash).toBe("#s5.2(c)");
  });

  it("reserves the phone match bar below the document and accounts for it when jumping", async () => {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query.includes("max-width"),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
    mocks.matches = { sectionUuids: ["s52", "s53"] };
    vi.stubGlobal("innerHeight", 1480);
    renderReader("/agreements/A", "s53", "/search?q=company+act&match=any_terms");
    await documentRendered();
    const strip = screen.getByRole("region", { name: "Search matches in this agreement" });
    expect(strip.closest("header")).toBeNull();
    expect(document.querySelector("article")!.compareDocumentPosition(strip) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    await waitFor(() => expect(scrollTops()).toContain(TOPS.s53 - LANDING_OFFSET));
    scrollTo.mockClear();
    Object.defineProperty(strip.parentElement!, "offsetHeight", { value: 64 });
    fireEvent.click(within(strip).getByRole("button", { name: "Previous matched section" }));
    await waitFor(() => expect(scrollTops().at(-1)).toBeGreaterThan(TOPS.s52));
    expect(2200 - scrollTops().at(-1)!).toBeLessThan(window.innerHeight - 64);
    fireEvent.click(within(strip).getByRole("button", { name: "Dismiss match navigation" }));
    expect(strip.isConnected).toBe(false);
  });

  it("brings a deep hit on a defined term into view with a few lines of context", async () => {
    renderReader("/agreements/A", "s52", "/search?q=company+act&match=any_terms");
    await documentRendered();
    await waitFor(() => expect(scrollTops().length).toBeGreaterThan(0));
    expect(document.querySelectorAll("mark.search-hit")).toHaveLength(2);
    const hit = document.querySelector('[data-term-id="1"] mark.search-hit');
    expect(hit?.textContent).toBe("Company");
    const y = scrollTops()[0];
    const hitY = hit!.getBoundingClientRect().top - y;
    expect(y).toBeGreaterThan(TOPS.s52);
    expect(hitY).toBeGreaterThan(LANDING_OFFSET);
    expect(hitY).toBeLessThan(window.innerHeight / 2);
  });

  it.each([
    { term: "shall", left: ["Company", "act"], covered: [] },
    { term: "Company", left: ["act"], covered: ["Company"] },
    { term: "pany shall", left: ["Com", "act"], covered: ["pany", " shall"] },
  ])("keeps the search's marks and its arrows beside the kept term $term", async ({ term, left, covered }) => {
    mocks.matches = { sectionUuids: ["s52", "s53"] };
    renderReader("/agreements/A", "s52", "/search?q=company+act&match=any_terms");
    await documentRendered();
    await waitFor(() => expect(scrollTops().length).toBeGreaterThan(0));
    const landed = scrollTops()[0];
    fireEvent.keyDown(window, { key: "f", ctrlKey: true });
    const input = await screen.findByRole("searchbox", { name: "Find in agreement" });
    fireEvent.change(input, { target: { value: term } });
    await screen.findByText(/^1 of \d+$/);
    expect(document.querySelector("mark.search-hit")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Close find" }));
    const text = (selector: string) => Array.from(document.querySelectorAll('[data-section-uuid="s52"] ' + selector), mark => mark.textContent);
    expect(text("mark.search-hit")).toEqual(left);
    expect(text("mark[data-search-hit]")).toEqual(covered);
    fireEvent.click(screen.getByRole("button", { name: "Next matched section" }));
    await waitFor(() => expect(scrollTops()).toContain(TOPS.s53 - LANDING_OFFSET));
    scrollTo.mockClear();
    fireEvent.click(screen.getByRole("button", { name: "Previous matched section" }));
    await waitFor(() => expect(scrollTops().length).toBeGreaterThan(0));
    if (!covered.length) expect(scrollTops().at(-1)).toBe(landed);
  });

  it("ignores a dormant keyword in tax mode", async () => {
    renderReader("/agreements/A", "s52", "/search?mode=tax&q=company");
    await documentRendered();
    expect(document.querySelector("mark.search-hit")).toBeNull();
  });

  it("can jump to a lone match when opening a whole agreement from search", async () => {
    mocks.matches = { sectionUuids: ["s53"] };
    renderReader("/agreements/A", undefined, "/search?standard_id=x");
    await documentRendered();
    const strip = screen.getByRole("region", { name: "Search matches in this agreement" });
    expect(screen.getByText("1 section")).toBeTruthy();
    const next = screen.getByRole("button", { name: "Next matched section" });
    next.focus();
    fireEvent.click(next);
    expect(scrollTops()).toContain(TOPS.s53 - LANDING_OFFSET);
    expect(strip.textContent).toContain("§5.3");
    expect(document.activeElement).toBe(screen.getByRole("link", { name: "Back to matches" }));
  });

  it("loads another page on request without losing the focused section", async () => {
    mocks.matches = { sectionUuids: ["s53"], hasMore: true };
    const { rerenderWithFocus } = renderReader("/agreements/A", "s53", "/search?mode=tax");
    await documentRendered();
    const strip = screen.getByRole("region", { name: "Search matches in this agreement" });
    expect(strip.textContent).toContain("1 of 1+");
    const more = screen.getByRole("button", { name: "Load more matched sections" });
    more.focus();
    fireEvent.click(more);
    mocks.isFetchingNextPage = true;
    rerenderWithFocus("s53");
    expect(document.activeElement).toBe(more);
    expect(more.getAttribute("aria-disabled")).toBe("true");
    fireEvent.click(more);
    expect(mocks.fetchNextPage).toHaveBeenCalledTimes(1);
    mocks.isFetchingNextPage = false;
    mocks.matches = { sectionUuids: ["s53", "s1"] };
    rerenderWithFocus("s53");
    expect(strip.textContent).toContain("2 of 2");
    expect(strip.textContent).toContain("§5.3");
    expect(screen.queryByRole("button", { name: "Load more matched sections" })).toBeNull();
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Next matched section" }));
  });

  it("does not take focus back if the reader moved away while loading more", async () => {
    mocks.matches = { sectionUuids: ["s53"], hasMore: true };
    const { rerenderWithFocus } = renderReader("/agreements/A", "s53", "/search?mode=tax");
    await documentRendered();
    const more = screen.getByRole("button", { name: "Load more matched sections" });
    more.focus();
    fireEvent.click(more);
    const dismiss = screen.getByRole("button", { name: "Dismiss match navigation" });
    dismiss.focus();
    mocks.matches = { sectionUuids: ["s53", "s1"] };
    rerenderWithFocus("s53");
    expect(document.activeElement).toBe(dismiss);
  });

  it("steps through matches in document order and wraps at both ends", async () => {
    mocks.matches = { sectionUuids: ["s53", "s1"] };
    renderReader("/agreements/A");
    await documentRendered();
    const strip = screen.getByRole("region", { name: "Search matches in this agreement" });
    expect(strip.textContent).toContain("2 sections");

    const next = screen.getByRole("button", { name: "Next matched section" });
    const previous = screen.getByRole("button", { name: "Previous matched section" });
    for (const button of [next, next, next, previous]) {
      fireEvent.click(button);
      expect(strip.textContent).toContain("Matched");
      expect(strip.textContent).not.toContain("Jumping");
      expect(strip.textContent).not.toContain("…");
    }
    await waitFor(() => expect(scrollTops().length).toBeGreaterThanOrEqual(4));
    expect(scrollTops().slice(0, 4)).toEqual(
      [TOPS.s1, TOPS.s53, TOPS.s1, TOPS.s53].map((top) => top - LANDING_OFFSET),
    );
    expect(strip.textContent).toContain("§5.3");
    expect(strip.textContent).toContain("2 of 2");
  });

  it("makes a new focus section the current match and reopens a dismissed strip", async () => {
    mocks.matches = { sectionUuids: ["s1", "s53"] };
    const { rerenderWithFocus } = renderReader("/agreements/A", "s53");
    await documentRendered();
    fireEvent.click(screen.getByRole("button", { name: "Dismiss match navigation" }));
    expect(screen.queryByRole("region", { name: "Search matches in this agreement" })).toBeNull();

    rerenderWithFocus("s1");
    const strip = screen.getByRole("region", { name: "Search matches in this agreement" });
    expect(strip.textContent).toContain("§1.1");
    await waitFor(() =>
      expect(scrollTo).toHaveBeenCalledWith({ top: TOPS.s1 - LANDING_OFFSET, behavior: "auto" }),
    );
  });
});

describe("AgreementReader reading tools", () => {
  it("labels the acquirer of a canceled deal without implying it closed", async () => {
    renderReader("/agreements/A");
    await documentRendered();
    expect(screen.getByText("Cancelled")).toBeTruthy();
    expect(screen.getByText("Acquirer: Buyer Inc")).toBeTruthy();
    expect(screen.getByRole("heading", { level: 1 }).title).toBe("Acme Corp, Acquirer: Buyer Inc");
    const tooltip = screen.getByTitle("Acquirer: Buyer Inc");
    // A long list of acquirers is cut before the target is.
    expect(screen.getByRole("heading", { level: 1 }).className).toMatch(/\bmax-w-full shrink-0\b/);
    expect(tooltip.className).toMatch(/\bshrink\b/);
    expect(within(tooltip).getByText("Acquirer:")).toBeTruthy();
  });

  async function toggleBodyOnly() {
    fireEvent.pointerDown(screen.getByRole("button", { name: "More options" }), { button: 0 });
    fireEvent.click(await screen.findByRole("menuitemcheckbox", { name: "Show body only" }));
    fireEvent.keyDown(screen.getByRole("menu"), { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("menu")).toBeNull());
  }

  it("keeps Contents and Find aligned with the visible document when toggling body only", async () => {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query.includes("min-width"),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
    renderReader("/agreements/A", "s52");
    await documentRendered();
    const panel = within(screen.getByRole("complementary", { name: "Contents" }));
    const front = { name: "Go to section: Front matter" };
    expect(panel.getByRole("button", front)).toBeTruthy();
    fireEvent.keyDown(window, { key: "f", ctrlKey: true });
    const input = await screen.findByRole("searchbox", { name: "Find in agreement" });
    fireEvent.change(input, { target: { value: "consideration" } });
    await screen.findByText("1 of 1");

    await toggleBodyOnly();
    expect(panel.queryByRole("button", front)).toBeNull();
    expect(panel.queryByRole("button", { name: "Go to section: Body" })).toBeNull();
    await screen.findByText("No results");
    const destination = panel.getByRole("button", { name: "Go to section: Section 5.3 Access" });
    fireEvent.click(destination);
    expect(destination.getAttribute("aria-current")).toBe("true");
    expect(scrollTops().at(-1)).toBe(TOPS.s53 - LANDING_OFFSET);

    await toggleBodyOnly();
    expect(panel.getByRole("button", front)).toBeTruthy();
    await screen.findByText("1 of 1");
    fireEvent.click(panel.getByRole("button", { name: "Hide contents" }));
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Contents" }));
  });

  it("leaves the body-only view for a link, or a Back, to text outside the body", async () => {
    const [article, covenants] = INDEX.outline;
    mocks.useReaderIndex.mockReturnValue({
      ...INDEX,
      outline: [article, covenants, { id: "x-exhibit-a", kind: "attachment", label: "A", title: "EXHIBIT A", anchor: { s: "backMatter", t: 0 } }],
      xrefs: [
        { at: { s: "s1", t: 0 }, span: [11, 22], text: "Section 5.2", status: "resolved", target: "x-exhibit-a" },
        { at: { s: "backMatter", t: 0 }, span: [18, 29], text: "Section 5.3", status: "resolved", target: "s5.3" },
      ],
    });
    mocks.backMatter = true;
    renderReader("/agreements/A");
    await documentRendered();
    await toggleBodyOnly();
    expect(screen.queryByText(/EXHIBIT A/)).toBeNull();

    fireEvent.click(screen.getByRole("link", { name: "Section 5.2" }));
    await screen.findByText(/EXHIBIT A/);
    await waitFor(() => expect(document.activeElement?.closest('[data-reader-region="backMatter"]')).toBeTruthy());

    fireEvent.click(await screen.findByRole("link", { name: "Section 5.3" }));
    await toggleBodyOnly();
    expect(screen.queryByText(/EXHIBIT A/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /^Back/ }));
    await screen.findByText(/EXHIBIT A/);
  });

  it("stays in the body-only view for a link inside the body", async () => {
    mocks.backMatter = true;
    renderReader("/agreements/A");
    await documentRendered();
    await toggleBodyOnly();
    fireEvent.click(screen.getByRole("link", { name: "Section 5.2" }));
    await waitFor(() => expect(scrollTops().at(-1)).toBe(TOPS["s52/1"] - LANDING_OFFSET));
    expect(screen.queryByText(/EXHIBIT A/)).toBeNull();
  });

  it.each([375, 820])("browses another article in Contents before jumping at %i px", async (width) => {
    vi.stubGlobal("innerWidth", width);
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query.includes("max-width") && width < 768,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
    renderReader("/agreements/A", "s1");
    await documentRendered();
    await waitFor(() => expect(scrollTops().at(-1)).toBe(TOPS.s1 - LANDING_OFFSET));
    const trigger = screen.getByRole("button", { name: "Contents" });
    const openContents = async () => {
      fireEvent.click(trigger);
      return within(await screen.findByRole("dialog", { name: "Contents" }));
    };
    const sheet = await openContents();
    const toggle = sheet.getByRole("button", { name: "Expand ARTICLE V COVENANTS" });
    toggle.focus();
    fireEvent.click(toggle);
    expect(document.activeElement).toBe(toggle);
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(scrollTops().at(-1)).toBe(TOPS.s1 - LANDING_OFFSET);
    fireEvent.click(sheet.getByRole("button", { name: "Go to section: Section 5.3 Access" }));
    await waitFor(() => expect(document.activeElement?.getAttribute("data-section-uuid")).toBe("s53"));
    expect(scrollTops().at(-1)).toBe(TOPS.s53 - LANDING_OFFSET);

    const reopened = await openContents();
    fireEvent.click(reopened.getByRole("button", { name: "Close" }));
    await waitFor(() => expect(document.activeElement).toBe(trigger));
    expect(scrollTops().at(-1)).toBe(TOPS.s53 - LANDING_OFFSET);
  });

  it("copies clean agreement and section links without the originating search", async ({ onTestFinished }) => {
    const writeText = vi.fn();
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    onTestFinished(() => { Reflect.deleteProperty(navigator, "clipboard"); });
    renderReader("/agreements/A?from=%2Fsearch%3Fq%3Dprivate&focusSectionUuid=s1");
    await documentRendered();
    expect(screen.queryByRole("button", { name: "Cite section" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Copy link" }));
    fireEvent.click(screen.getByRole("button", { name: "Copy link to Section 1.1 Definitions" }));
    const url = window.location.origin + "/agreements/A";
    await waitFor(() => expect(writeText.mock.calls).toEqual([[url], [url + "?focusSectionUuid=s1"]]));
  });

  it("exposes section actions without hover on a touch tablet", async () => {
    vi.stubGlobal("innerWidth", 820);
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query === "(hover: none)",
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
    renderReader("/agreements/A");
    await documentRendered();
    fireEvent.click(screen.getByRole("button", { name: "Actions for Section 1.1 Definitions" }));
    expect(await screen.findByRole("button", { name: "Copy text of Section 1.1 Definitions" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Copy link to Section 1.1 Definitions" })).toBeTruthy();
  });

  it("lets mobile readers jump from the body-only Contents sheet", async () => {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query.includes("max-width"),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
    renderReader("/agreements/A", "s52");
    await documentRendered();
    await toggleBodyOnly();
    fireEvent.click(screen.getByRole("button", { name: "Contents" }));
    const sheet = within(await screen.findByRole("dialog", { name: "Contents" }));
    expect(sheet.queryByRole("button", { name: "Go to section: Front matter" })).toBeNull();
    fireEvent.click(sheet.getByRole("button", { name: "Go to section: Section 5.3 Access" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Contents" })).toBeNull());
    expect(scrollTops().at(-1)).toBe(TOPS.s53 - LANDING_OFFSET);
  });

  it("keeps the options menu open across preference changes until dismissed", async () => {
    renderReader("/agreements/A");
    await documentRendered();
    fireEvent.pointerDown(screen.getByRole("button", { name: "More options" }), { button: 0 });
    for (const name of ["Large", "Fade text", "Underline all, incl. common words"]) {
      const item = await screen.findByRole("menuitemradio", { name });
      fireEvent.click(item);
      expect(item.getAttribute("aria-checked")).toBe("true");
    }
    const periods = screen.getByRole("menuitemcheckbox", { name: "Accent periods" });
    fireEvent.click(periods);
    expect(periods.getAttribute("aria-checked")).toBe("true");
    fireEvent.keyDown(screen.getByRole("menu"), { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("menu")).toBeNull());
  });
});

describe("AgreementReader find shortcut", () => {
  it("scrolls the next match above the keyboard without moving a visible match", async () => {
    vi.stubGlobal("innerHeight", 844);
    vi.stubGlobal("visualViewport", { offsetTop: 40, height: 410 });
    renderReader("/agreements/A");
    await documentRendered();
    fireEvent.keyDown(window, { key: "f", ctrlKey: true });
    const input = await screen.findByRole("searchbox", { name: "Find in agreement" });
    fireEvent.change(input, { target: { value: "Notice" } });
    await screen.findByText("1 of 2");
    const marks = document.querySelectorAll("mark[data-find-hit]");
    marks[0].getBoundingClientRect = () => new DOMRect(0, 410, 30, 20);
    marks[1].getBoundingClientRect = () => new DOMRect(0, 610, 30, 20);
    scrollTo.mockClear();

    fireEvent.keyDown(input, { key: "Enter" });
    expect(scrollTo).toHaveBeenCalledOnce();
    const landing = 610 - scrollTops()[0];
    expect(landing).toBeGreaterThan(LANDING_OFFSET);
    expect(landing + 20).toBeLessThan(450);
    fireEvent.keyDown(input, { key: "Enter", shiftKey: true });
    expect(scrollTo).toHaveBeenCalledOnce();
  });

  it("scrolls a match out from behind the find panel, but not one beside it", async () => {
    vi.stubGlobal("innerHeight", 900);
    renderReader("/agreements/A");
    await documentRendered();
    fireEvent.keyDown(window, { key: "f", ctrlKey: true });
    const input = await screen.findByRole("searchbox", { name: "Find in agreement" });
    const panel = screen.getByRole("search", { name: "Find in agreement" });
    panel.getBoundingClientRect = () => new DOMRect(1000, 130, 380, 200);
    fireEvent.change(input, { target: { value: "Notice" } });
    await screen.findByText("1 of 2");
    const marks = document.querySelectorAll("mark[data-find-hit]");
    marks[0].getBoundingClientRect = () => new DOMRect(500, 250, 40, 20);
    marks[1].getBoundingClientRect = () => new DOMRect(1100, 250, 40, 20);
    vi.stubGlobal("scrollY", 1000);
    scrollTo.mockClear();

    fireEvent.keyDown(input, { key: "Enter" });
    expect(scrollTo).toHaveBeenCalledOnce();
    expect(1250 - scrollTops()[0]).toBeGreaterThan(330);
    fireEvent.keyDown(input, { key: "Enter" });
    expect(scrollTo).toHaveBeenCalledOnce();
  });

  it("lands a section jump below the open find panel", async () => {
    const { rerenderWithFocus } = renderReader("/agreements/A");
    await documentRendered();
    fireEvent.keyDown(window, { key: "f", ctrlKey: true });
    const panel = await screen.findByRole("search", { name: "Find in agreement" });
    panel.getBoundingClientRect = () => new DOMRect(-100, 130, 380, 200);
    scrollTo.mockClear();
    rerenderWithFocus("s53");
    await waitFor(() => expect(scrollTops()).toContain(TOPS.s53 - 330 - 28));
  });

  it("reads the section marker below the find panel while it is open", async () => {
    vi.stubGlobal("innerHeight", 900);
    const lines: string[] = [];
    vi.stubGlobal("IntersectionObserver", class {
      constructor(_: unknown, options?: IntersectionObserverInit) {
        if (/^-\d+px 0px -\d+px 0px$/.test(options?.rootMargin ?? "")) lines.push(options!.rootMargin!.split(" ")[0]);
      }
      observe() {}
      disconnect() {}
    });
    vi.stubGlobal("ResizeObserver", class {
      callback: () => void;
      constructor(callback: () => void) { this.callback = callback; }
      observe() { this.callback(); }
      disconnect() {}
    });
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      if (this.getAttribute("role") === "search") return new DOMRect(-100, 130, 380, 200);
      return new DOMRect(0, 0, 0, this.tagName === "HEADER" ? 48 : 10);
    });
    renderReader("/agreements/A");
    await documentRendered();
    const closed = lines.at(-1);
    const toggle = screen.getByRole("button", { name: /^Find/ });
    fireEvent.click(toggle);
    await waitFor(() => expect(lines.at(-1)).toBe("-366px"));
    fireEvent.click(toggle);
    await waitFor(() => expect(lines.at(-1)).toBe(closed));
  });

  it("starts a new search from a match in view, not one behind the find panel", async () => {
    vi.stubGlobal("innerHeight", 900);
    const rects = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      if (this.getAttribute("role") === "search") return new DOMRect(300, 130, 380, 200);
      if (!this.hasAttribute("data-find-hit")) return new DOMRect(0, 0, 0, 0);
      const marks = [...document.querySelectorAll("mark[data-find-hit]")];
      return new DOMRect(500, marks.indexOf(this) ? 500 : 250, 40, 20);
    });
    renderReader("/agreements/A");
    await documentRendered();
    fireEvent.keyDown(window, { key: "f", ctrlKey: true });
    const input = await screen.findByRole("searchbox", { name: "Find in agreement" });
    scrollTo.mockClear();
    fireEvent.change(input, { target: { value: "Notice" } });
    await screen.findByText("2 of 2");
    expect(scrollTo).not.toHaveBeenCalled();
    rects.mockRestore();
  });

  it.each([false, true])("keeps the whole header while Find is open, and toggles from its button (mobile %s)", async (mobile) => {
    if (mobile) vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query.includes("max-width"),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
    renderReader("/agreements/A");
    await documentRendered();
    const row = screen.getByRole("heading", { level: 1 }).closest("header")!.firstElementChild!;
    const closed = row.textContent;
    const controls = row.querySelectorAll("a, button").length;
    const toggle = screen.getByRole("button", { name: /^Find/ });
    fireEvent.click(toggle);
    await screen.findByRole("searchbox", { name: "Find in agreement" });
    expect(row.textContent).toBe(closed);
    expect(row.querySelectorAll("a, button")).toHaveLength(controls);
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    fireEvent.click(toggle);
    expect(screen.queryByRole("search", { name: "Find in agreement" })).toBeNull();
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    await waitFor(() => expect(document.activeElement).toBe(toggle));
  });

  it("opens and focuses the find panel on Cmd+F or Ctrl+F", async () => {
    renderReader("/agreements/A");
    await documentRendered();
    expect(screen.queryByRole("searchbox", { name: "Find in agreement" })).toBeNull();

    // fireEvent returns false when the handler called preventDefault.
    expect(fireEvent.keyDown(window, { key: "f", metaKey: true })).toBe(false);
    const input = await screen.findByRole("searchbox", { name: "Find in agreement" });
    await waitFor(() => expect(document.activeElement).toBe(input));

    // A second Cmd+F inside the input goes to the browser's own find.
    expect(fireEvent.keyDown(input, { key: "f", metaKey: true })).toBe(true);

    fireEvent.keyDown(input, { key: "Escape" });
    const findButton = await screen.findByRole("button", { name: /Find/ });
    await waitFor(() => expect(document.activeElement).toBe(findButton));

    expect(fireEvent.keyDown(window, { key: "F", ctrlKey: true })).toBe(false);
    await screen.findByRole("searchbox", { name: "Find in agreement" });
  });

  it("leaves other key combinations alone", async () => {
    renderReader("/agreements/A");
    await documentRendered();
    expect(fireEvent.keyDown(window, { key: "f", metaKey: true, shiftKey: true })).toBe(true);
    expect(fireEvent.keyDown(window, { key: "f", ctrlKey: true, altKey: true })).toBe(true);
    expect(fireEvent.keyDown(window, { key: "g", metaKey: true })).toBe(true);
    expect(fireEvent.keyDown(window, { key: "f" })).toBe(true);
    await act(async () => {});
    expect(screen.queryByRole("searchbox", { name: "Find in agreement" })).toBeNull();
  });
});

describe("AgreementReader on a page that nginx served", () => {
  const SERVED = [
    '<div class="agreement-page"><div class="agreement-main"><div class="agreement-opening">',
    "<p>First words.</p><p>Access text.</p></div></div>",
    '<section class="agreement-outline"><ol><li>ARTICLE V COVENANTS<ol><li>Section 5.3 Access</li></ol></li></ol></section></div>',
  ].join("");
  /** The served paragraph at the reading line is 160px down the window after a scroll of 300. */
  const served: Record<string, number> = { "First words.": 200, "Access text.": 460 };

  function layOut() {
    vi.mocked(HTMLElement.prototype.getBoundingClientRect).mockImplementation(function (this: HTMLElement) {
      if (this.tagName === "HEADER") return new DOMRect(0, 64, 100, 48);
      if (this.closest(".agreement-page")) return new DOMRect(0, (served[this.textContent!] ?? 2000) - window.scrollY, 100, 10);
      const block = this.closest("[data-anchor],[data-section-uuid]");
      const key = block?.getAttribute("data-anchor") ?? block?.getAttribute("data-section-uuid") ?? "";
      return new DOMRect(0, ({ ...TOPS, "body/0": 700, "body/1": 760, "s53/0": 1540 }[key] ?? 0) - window.scrollY, 100, 10);
    });
    vi.spyOn(document, "createRange").mockImplementation(() => {
      const range = new Range();
      range.getClientRects = () => Object.assign(
        [range.startContainer.parentElement!.getBoundingClientRect()], { item: () => null });
      return range;
    });
    scrollTo.mockImplementation(({ top }: ScrollToOptions) => {
      window.scrollY = top ?? 0;
      window.dispatchEvent(new Event("scroll"));
    });
  }
  const opening = (text: string) => XML.replace("<body>", `<body><text>First words.</text><text>${text}</text>`);
  const landed = () => act(() => new Promise<void>((resolve) => { setTimeout(resolve, 100); }));

  let lastView: ReturnType<typeof renderReader>;
  async function open(xml: string, scrolled: boolean, focus?: string, hash = "") {
    layOut();
    mocks.served = SERVED;
    mocks.loading = true;
    const original = AGREEMENT.xml;
    AGREEMENT.xml = xml;
    const view = lastView = renderReader(`/agreements/A${hash}`, focus);
    if (scrolled) {
      fireEvent.wheel(window);
      window.scrollY = 300;
      fireEvent.scroll(window);
    }
    mocks.loading = false;
    view.rerenderWithFocus(focus);
    await waitFor(() => expect(document.querySelector('[data-anchor="s53/0"]')).toBeTruthy());
    await landed();
    AGREEMENT.xml = original;
  }

  it("shows no empty text between the served page and the reader", async () => {
    layOut();
    mocks.served = SERVED;
    mocks.loading = true;
    const view = renderReader("/agreements/A");
    const added: string[] = [];
    const observer = new MutationObserver((records) => {
      // A text that has gone again is only in the removed nodes.
      for (const { addedNodes, removedNodes } of records) {
        for (const node of [...addedNodes, ...removedNodes]) added.push(node.textContent ?? "");
      }
    });
    observer.observe(document.body, { childList: true, subtree: true });
    mocks.loading = false;
    view.rerenderWithFocus();
    await waitFor(() => expect(document.querySelector('[data-anchor="s53/0"]')).toBeTruthy());
    await landed();
    observer.disconnect();
    expect(added.join()).toContain("Access text.");
    expect(added.join()).not.toContain("Loading agreement text");
  });

  it("goes from redacted to full text without empty text, at the reader's own place", async () => {
    const original = AGREEMENT.xml;
    await open(original, true);
    window.scrollY = 1400;
    fireEvent.scroll(window);
    await act(() => new Promise<void>((resolve) => { setTimeout(resolve, 350); }));
    const added: string[] = [];
    const observer = new MutationObserver((records) => {
      // A text that has gone again is only in the removed nodes.
      for (const { addedNodes, removedNodes } of records) {
        for (const node of [...addedNodes, ...removedNodes]) added.push(node.textContent ?? "");
      }
    });
    observer.observe(document.body, { childList: true, subtree: true });
    mocks.loading = true;
    lastView.rerenderWithFocus();
    // The served page is shorter, so the browser moves up.
    window.scrollY = 300;
    fireEvent.scroll(window);
    AGREEMENT.xml = opening("Full text.");
    mocks.loading = false;
    lastView.rerenderWithFocus();
    await screen.findByText("Full text.");
    await landed();
    observer.disconnect();
    AGREEMENT.xml = original;
    expect(added.join()).not.toContain("Loading agreement text");
    expect(window.scrollY).toBe(1400);
  });

  it.each([undefined, "s52"])("keeps the words that the person scrolled to (link to %s)", async (focus) => {
    await open(opening("Access  text."), true, focus);
    const block = document.querySelector<HTMLElement>('[data-anchor="body/1"]')!;
    expect(block.getBoundingClientRect().top).toBe(160);
  });

  it("saves the place of the person, so that a reload finds it", async () => {
    const before = window.history.state;
    window.history.replaceState({ key: "default" }, "");
    await open(opening("Access text."), true);
    fireEvent(document, new Event("visibilitychange"));
    expect(window.history.state.usr?.readerY).toBe(window.scrollY);
    window.history.replaceState(before, "");
  });

  it.each([
    { name: "focus", focus: "gone", hash: "", message: true },
    { name: "hash", focus: undefined, hash: "#s9.9", message: true },
    { name: "good hash", focus: undefined, hash: "#s5.2(c)", message: false },
  ])("stays where the person scrolled, and says when the link names a section that is gone: $name", async ({ focus, hash, message }) => {
    mocks.sections = [{ section_uuid: "s53", standard_id: [], article_order: 1, section_order: 9 }];
    const { result } = renderHook(() => useToast());
    act(() => result.current.dismiss());
    await open(opening("Access text."), true, focus, hash);
    const said = result.current.toasts.filter(({ open, title }) => open && title === "This section is no longer in this agreement.");
    expect(said).toHaveLength(message ? 1 : 0);
    expect(document.querySelector<HTMLElement>('[data-anchor="body/1"]')!.getBoundingClientRect().top).toBe(160);
  });

  it("goes to the target of a link when the person has not scrolled", async () => {
    await open(opening("Access text."), false, "s52");
    expect(window.scrollY).toBe(920 - LANDING_OFFSET);
  });

  it("goes to the start of the body when the words are redacted", async () => {
    await open(opening("[REDACTED]"), true);
    expect(document.querySelector('[data-anchor="body/0"]')!.getBoundingClientRect().top).toBe(160);
  });
});
