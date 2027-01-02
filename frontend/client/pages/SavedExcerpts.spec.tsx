// @vitest-environment jsdom
import { onlineManager, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { fetchAgreementMetadataBatch, fetchSectionDetailsBatch } from "@/components/favorites/api";
import { FavoritesProvider } from "@/contexts/FavoritesContext";
import { Toaster } from "@/components/ui/toaster";
import { ReaderBackLink } from "@/components/reader/ReaderBackLink";
import { parseAgreementOrigin } from "@/lib/agreement-links";
import { sanitizeAnalyticsPath } from "@/lib/analytics";
import { useSavedExcerpts } from "@/hooks/use-saved-excerpts";
import { toast } from "@/hooks/use-toast";
import { ApiError } from "@/lib/api/client";
import * as api from "@/lib/favorites-api";
import { keys } from "@/lib/query-keys";
import SavedExcerpts from "./SavedExcerpts";

const auth = vi.hoisted(() => ({ id: "reader" as string | null }));
vi.mock("@/hooks/use-mobile", () => ({ useIsMobile: () => false }));
vi.mock("@/components/favorites/api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/components/favorites/api")>()),
  fetchAgreementMetadataBatch: vi.fn(async () => ({})),
  fetchSectionDetailsBatch: vi.fn(async () => ({})),
}));
vi.mock("@/hooks/use-auth", () => ({
  useAuth: () => auth.id
    ? { status: "authenticated", user: { id: auth.id } }
    : { status: "anonymous", user: null },
}));
vi.mock("@/lib/favorites-api", async (original) => ({
  ...(await original<typeof api>()),
  listFavorites: vi.fn(),
  patchFavorite: vi.fn(),
  deleteFavorite: vi.fn(),
}));

const quote = "A full passage\n  with <markup> and line breaks.";
const excerpt: api.Favorite = {
  id: "f1",
  item_type: "excerpt",
  item_uuid: "selection-1",
  project_id: "p1",
  project_ids: ["p1"],
  agreement_uuid: "a1",
  context: {
    agreement_uuid: "a1", section_uuid: "s1", section_title: "Survival",
    target: "Acme", acquirer: "Buyer", quote,
  },
  note: "Compare dates",
  tags: [],
  created_at: "2024-11-02",
  updated_at: null,
};

function renderPage() {
  const client = new QueryClient();
  client.setQueryData(keys.favorites.list("reader"), [excerpt]);
  const page = () => (
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={["/account/excerpts"]}>
        <FavoritesProvider><SavedExcerpts /></FavoritesProvider>
      </MemoryRouter>
    </QueryClientProvider>
  );
  const { rerender } = render(page());
  return { client, refresh: () => rerender(page()) };
}

beforeEach(() => {
  auth.id = "reader";
  vi.mocked(api.listFavorites).mockResolvedValue([excerpt]);
});

afterEach(() => {
  cleanup();
  onlineManager.setOnline(true);
  vi.resetAllMocks();
  vi.unstubAllGlobals();
});

describe("Saved excerpts", () => {
  it.each(["Back to Saved excerpts", "Browser Back", "Switch accounts"])(
    "returns from a passage to the same private view only for its owner (%s)", async (action) => {
      function Reader() {
        const location = useLocation();
        const navigate = useNavigate();
        const origin = parseAgreementOrigin(new URLSearchParams(location.search).get("from"));
        return <>
          <ReaderBackLink origin={origin} compact />
          <button onClick={() => navigate(-1)}>Browser Back</button>
        </>;
      }
      vi.mocked(fetchSectionDetailsBatch).mockResolvedValue({
        s1: {
          section_uuid: "s1", agreement_uuid: "a1", section_title: "Survival", article_title: null, xml: null,
          section_standard_id: ["s", "r"], standard_id_labels: { s: "Survival", r: "Remedies" },
        },
      });
      const client = new QueryClient();
      const page = () => (
        <QueryClientProvider client={client}>
          <MemoryRouter initialEntries={["/account/excerpts"]}>
            <FavoritesProvider>
              <Routes>
                <Route path="/account/excerpts" element={<SavedExcerpts />} />
                <Route path="/agreements/:id" element={<Reader />} />
              </Routes>
            </FavoritesProvider>
          </MemoryRouter>
        </QueryClientProvider>
      );
      const scrollBy = vi.fn();
      vi.stubGlobal("scrollBy", scrollBy);
      const { rerender } = render(page());
      const group = await screen.findByRole("radio", { name: "By clause type" });
      await waitFor(() => expect(group).toHaveProperty("disabled", false));
      fireEvent.click(group);
      fireEvent.click(screen.getByRole("button", { name: "Filter by clause type" }));
      fireEvent.click(screen.getByRole("checkbox", { name: "Remedies" }));
      fireEvent.click(screen.getByRole("button", { name: "Done (1)" }));
      fireEvent.change(screen.getByRole("searchbox"), { target: { value: "dates" } });
      const link = screen.getByRole("link", { name: "Open passage" });
      expect(link.getAttribute("href")).toBe("/agreements/a1?from=%2Faccount%2Fexcerpts&focusSectionUuid=s1#excerpt=f1");
      vi.spyOn(link, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 175, 80, 25));
      fireEvent.click(link);
      const back = await screen.findByRole("link", { name: "Back to Saved excerpts" });
      expect(back.getAttribute("href")).toBe("/account/excerpts");
      if (action === "Switch accounts") {
        auth.id = "another-reader";
        rerender(page());
      }
      fireEvent.click(action === "Browser Back" ? screen.getByText(action) : back);
      const search = await screen.findByRole("searchbox");
      if (action === "Switch accounts") {
        expect(search).toHaveProperty("value", "");
        expect(screen.getByRole("radio", { name: "By agreement" }).getAttribute("aria-checked")).toBe("true");
        return;
      }
      expect(search).toHaveProperty("value", "dates");
      expect(screen.getByRole("radio", { name: "By clause type" }).getAttribute("aria-checked")).toBe("true");
      expect(screen.getAllByRole("heading", { level: 2 }).map(el => el.textContent)).toEqual(["Remedies"]);
      await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("link", { name: "Open passage" })));
      expect(scrollBy).toHaveBeenCalledWith(expect.objectContaining({ top: -175 }));
    },
  );

  it("groups by agreement, date and every assigned type without inflating the saved count", async () => {
    vi.mocked(api.listFavorites).mockResolvedValueOnce([
      { ...excerpt, context: { ...excerpt.context, section_title: "Section 9.5 Survival" } },
      { ...excerpt, id: "f2", item_uuid: "selection-2", created_at: "2024-11-01",
        context: { ...excerpt.context, quote: "Second passage" } },
      { ...excerpt, id: "f3", item_uuid: "selection-3", created_at: "2024-11-01",
        agreement_uuid: "a2", context: { agreement_uuid: "a2", target: "Alder", quote: "Front matter" } },
    ]);
    vi.mocked(fetchAgreementMetadataBatch).mockResolvedValueOnce({
      a1: { agreement_uuid: "a1", year: 2021, target: "Acme", acquirer: "Buyer", transaction_price_total: null },
    });
    vi.mocked(fetchSectionDetailsBatch).mockResolvedValueOnce({
      s1: {
        section_uuid: "s1", agreement_uuid: "a1", section_title: "Survival", article_title: null, xml: null,
        section_standard_id: ["survival", "remedies", "survival"],
        standard_id_labels: { survival: "Survival Period", remedies: "Remedies" },
      },
    });
    renderPage();
    expect(await screen.findByText("2021")).toBeTruthy();
    expect(screen.getByText("§9.5")).toBeTruthy();
    expect(screen.getAllByRole("heading", { level: 2 })).toHaveLength(2);
    expect(fetchAgreementMetadataBatch).toHaveBeenCalledExactlyOnceWith(["a1", "a2"]);
    expect(fetchSectionDetailsBatch).toHaveBeenCalledExactlyOnceWith(["s1"]);

    fireEvent.click(screen.getByRole("radio", { name: "By date" }));
    const headings = () => screen.getAllByRole("heading", { level: 2 }).map((el) => el.textContent);
    expect(headings()).toEqual(["Nov 02, 2024", "Nov 01, 2024"]);
    fireEvent.click(screen.getByRole("radio", { name: "By clause type" }));
    expect(headings()).toEqual(["No clause type", "Remedies", "Survival Period"]);
    expect(screen.getAllByRole("blockquote")).toHaveLength(5);
    expect(screen.getByText("3 saved")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Filter by clause type" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Remedies" }));
    fireEvent.click(screen.getByRole("button", { name: "Done (1)" }));
    expect(headings()).toEqual(["Remedies"]);
    expect(screen.getByText("2 of 3 saved")).toBeTruthy();
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "second" } });
    expect(screen.getByRole("blockquote").textContent).toBe("Second passage");
    fireEvent.click(screen.getByRole("radio", { name: "By agreement" }));
    expect(screen.getByText("1 of 3 saved")).toBeTruthy();
    expect(screen.getByRole("blockquote").textContent).toBe("Second passage");
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "Front matter" } });
    expect(screen.queryByRole("blockquote")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(screen.getAllByRole("blockquote")).toHaveLength(3);
    fireEvent.click(screen.getByRole("button", { name: "Filter by clause type" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Remedies" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Survival Period" }));
    fireEvent.click(screen.getByRole("button", { name: "Done (2)" }));
    expect(screen.getAllByRole("blockquote")).toHaveLength(2);
    expect(fetchSectionDetailsBatch).toHaveBeenCalledTimes(1);
  });

  it("keeps a new section pending while the previous batch still supplies clause names", async () => {
    const first = {
      section_uuid: "s1", agreement_uuid: "a1", section_title: "Survival", article_title: null, xml: null,
      section_standard_id: ["survival"], standard_id_labels: { survival: "Survival Period" },
    };
    let finish!: (value: { s1: typeof first; s2: typeof first }) => void;
    vi.mocked(fetchSectionDetailsBatch)
      .mockResolvedValueOnce({ s1: first })
      .mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    const { client } = renderPage();
    const byType = await screen.findByRole("radio", { name: "By clause type" });
    await waitFor(() => expect(byType).toHaveProperty("disabled", false));
    fireEvent.click(byType);
    expect(screen.getByRole("heading", { name: "Survival Period" })).toBeTruthy();
    client.setQueryData(keys.favorites.excerpts("reader"), [excerpt,
      { ...excerpt, id: "f2", context: { ...excerpt.context, section_uuid: "s2" } },
    ]);
    expect(await screen.findByRole("heading", { name: "Loading clause types…" })).toBeTruthy();
    expect(screen.queryByText("Clause type unavailable")).toBeNull();
    finish({ s1: first, s2: { ...first, section_uuid: "s2" } });
    await waitFor(() => expect(screen.queryByRole("heading", { name: "Loading clause types…" })).toBeNull());
    expect(screen.getAllByRole("blockquote")).toHaveLength(2);
  });

  it("preserves excerpts from unavailable sections without treating them as unlabeled", async () => {
    vi.mocked(fetchSectionDetailsBatch).mockResolvedValueOnce({ s1: null });
    renderPage();
    const byType = await screen.findByRole("radio", { name: "By clause type" });
    await waitFor(() => expect(screen.getByRole("button", { name: "Filter by clause type" })).toHaveProperty("disabled", false));
    fireEvent.click(byType);
    expect(screen.getByRole("heading", { name: "Clause type unavailable" })).toBeTruthy();
    expect(screen.getByRole("blockquote").textContent).toBe(quote);
    expect(screen.getByRole("link", { name: "Open passage" }).getAttribute("href")).toContain("focusSectionUuid=s1");
  });

  it("keeps an excerpt of an agreement that is no longer available, without links to it", async () => {
    vi.mocked(fetchAgreementMetadataBatch).mockResolvedValueOnce({ a1: null });
    renderPage();
    expect(await screen.findByText("This agreement is no longer available.")).toBeTruthy();
    expect(screen.getByRole("blockquote").textContent).toBe(quote);
    expect(screen.queryByRole("link", { name: "Open passage" })).toBeNull();
    expect(screen.queryByTitle("Go to saved passage")).toBeNull();
    expect(screen.getByRole("button", { name: "Edit note" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Remove" })).toBeTruthy();
  });

  it("keeps the full text out of the source URL, copies only the quote and searches locally", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal("navigator", { clipboard: { writeText } });
    renderPage();
    const source = await screen.findByRole("link", { name: "Acme — Buyer Survival" });
    const path = "/agreements/a1?from=%2Faccount%2Fexcerpts&focusSectionUuid=s1";
    const links = [source, screen.getByTitle("Go to saved passage"), screen.getByRole("link", { name: "Open passage" })];
    for (const link of links) {
      const href = link.getAttribute("href")!;
      expect(href).toBe(`${path}#excerpt=f1`);
      expect(sanitizeAnalyticsPath(href)).toBe(path);
    }
    expect(screen.getByRole("blockquote").textContent).toBe(quote);
    fireEvent.click(screen.getByRole("button", { name: "Copy text" }));
    expect(await screen.findByRole("button", { name: "Copied" })).toBeTruthy();
    expect(writeText).toHaveBeenCalledWith(quote);

    const input = screen.getByRole("searchbox");
    for (const value of ["buyer", "SURVIVAL", "passage", "dates"]) {
      fireEvent.change(input, { target: { value } });
      expect(screen.getByRole("blockquote").textContent).toBe(quote);
    }
    fireEvent.change(input, { target: { value: "missing" } });
    expect(screen.queryByRole("blockquote")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Clear search" }));
    expect(screen.getByRole("blockquote")).toBeTruthy();
    expect(api.listFavorites).toHaveBeenCalledExactlyOnceWith("excerpt");
  });

  it("shares a draft across clause groups and keeps pending saves through a filter change", async () => {
    vi.mocked(fetchSectionDetailsBatch).mockResolvedValueOnce({
      s1: {
        section_uuid: "s1", agreement_uuid: "a1", section_title: "Survival", article_title: null, xml: null,
        section_standard_id: ["survival", "remedies"], standard_id_labels: { survival: "Survival", remedies: "Remedies" },
      },
    });
    let reject!: (error: Error) => void;
    vi.mocked(api.patchFavorite).mockImplementationOnce(() => new Promise((_, fail) => { reject = fail; }));
    renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Draft" } });
    const byType = screen.getByRole("radio", { name: "By clause type" });
    await waitFor(() => expect(byType).toHaveProperty("disabled", false));
    fireEvent.click(byType);
    const editors = screen.getAllByRole("textbox");
    expect(editors).toHaveLength(2);
    fireEvent.change(editors[1], { target: { value: "Revised" } });
    expect(editors[0]).toHaveProperty("value", "Revised");
    fireEvent.keyDown(editors[0], { key: "Enter" });
    const search = screen.getByRole("searchbox");
    fireEvent.change(search, { target: { value: "missing" } });
    expect(screen.queryByRole("textbox")).toBeNull();
    fireEvent.change(search, { target: { value: "" } });
    expect(screen.getAllByRole("textbox")[1]).toHaveProperty("readOnly", true);
    await waitFor(() => expect(api.patchFavorite).toHaveBeenCalledExactlyOnceWith("f1", { note: "Revised", base_note: "Compare dates" }));
    reject(new Error("offline"));
    expect(await screen.findAllByRole("alert")).toHaveLength(2);
    fireEvent.click(screen.getByRole("radio", { name: "By date" }));
    expect(screen.getByRole("textbox")).toHaveProperty("value", "Revised");
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.getByText("Compare dates")).toBeTruthy();
  });

  it("keeps offline edits available to retry, then updates the note in both lists", async () => {
    const updated = { ...excerpt, note: "Reviewed" };
    vi.mocked(api.patchFavorite)
      .mockRejectedValueOnce(new Error("offline"))
      .mockResolvedValueOnce({ favorite: updated })
      .mockResolvedValueOnce({ favorite: { ...excerpt, note: null } });
    const { client } = renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: " Reviewed " } });
    onlineManager.setOnline(false);
    fireEvent.click(screen.getByRole("button", { name: "Save note" }));
    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.getByRole("textbox")).toHaveProperty("value", " Reviewed ");
    expect(screen.getByRole("textbox")).toHaveProperty("readOnly", false);
    onlineManager.setOnline(true);
    fireEvent.keyDown(screen.getByRole("textbox"), { key: "Enter" });
    expect(await screen.findByText("Reviewed", { ignore: "textarea" })).toBeTruthy();
    expect(api.patchFavorite).toHaveBeenCalledWith("f1", { note: "Reviewed", base_note: "Compare dates" });
    expect(client.getQueryData(keys.favorites.list("reader"))).toEqual([updated]);

    fireEvent.click(screen.getByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "  " } });
    fireEvent.click(screen.getByRole("button", { name: "Save note" }));
    expect(await screen.findByRole("button", { name: "Add note" })).toBeTruthy();
    expect(api.patchFavorite).toHaveBeenLastCalledWith("f1", { note: null, base_note: "Reviewed" });
  });

  it.each(["Save note", "Cancel"])("keeps both notes in view after a refused save, then settles on %s", async (choice) => {
    vi.mocked(api.patchFavorite)
      .mockRejectedValueOnce(new ApiError({
        message: "The note was changed somewhere else.", status: 409, code: "note_conflict",
        bodyText: JSON.stringify({ favorite: { ...excerpt, note: "From the other tab" } }),
      }))
      .mockResolvedValueOnce({ favorite: { ...excerpt, note: "Mine, edited" } });
    renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Mine" } });
    fireEvent.click(screen.getByRole("button", { name: "Save note" }));
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("From the other tab");
    expect(screen.getByRole("textbox")).toHaveProperty("value", "Mine");
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Mine, edited" } });
    expect(screen.getByRole("alert").textContent).toContain("From the other tab");
    fireEvent.click(screen.getByRole("button", { name: choice }));
    expect(await screen.findByText(choice === "Cancel" ? "From the other tab" : "Mine, edited")).toBeTruthy();
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(vi.mocked(api.patchFavorite).mock.calls.slice(1)).toEqual(choice === "Cancel" ? [] : [
      ["f1", { note: "Mine, edited", base_note: "From the other tab" }],
    ]);
  });

  it.each(["another account", "another page"])("reports a note that fails after a move to %s once, to its owner only", async (move) => {
    let fail!: () => void;
    vi.mocked(api.patchFavorite).mockImplementationOnce(() => new Promise((_, reject) => { fail = () => reject(new Error("offline")); }));
    const client = new QueryClient();
    const page = (open: boolean) => (
      <QueryClientProvider client={client}>
        <MemoryRouter>
          <FavoritesProvider>{open && <SavedExcerpts />}</FavoritesProvider>
          <Toaster />
        </MemoryRouter>
      </QueryClientProvider>
    );
    const { rerender } = render(page(true));
    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Private text" } });
    fireEvent.click(screen.getByRole("button", { name: "Save note" }));
    await waitFor(() => expect(api.patchFavorite).toHaveBeenCalledOnce());
    if (move === "another account") auth.id = "another-reader";
    rerender(page(move === "another account"));
    await act(async () => fail());
    if (move === "another account") {
      expect(screen.queryByText("Couldn’t save your note")).toBeNull();
      expect(await screen.findByText("Compare dates")).toBeTruthy();
      expect(screen.queryByRole("textbox")).toBeNull();
      return;
    }
    expect(await screen.findByText("Couldn’t save your note")).toBeTruthy();
    rerender(page(true));
    expect(await screen.findByRole("textbox")).toHaveProperty("value", "Private text");
    expect(screen.getByRole("alert").textContent).toContain("Couldn’t save the note");
  });

  it("does not repeat in a message what the open editor already says", async () => {
    vi.mocked(api.patchFavorite).mockRejectedValueOnce(new Error("offline"));
    render(<Toaster />);
    // Replaces a message of an earlier test.
    act(() => { toast({ title: "Earlier message" }); });
    renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Draft" } });
    fireEvent.click(screen.getByRole("button", { name: "Save note" }));
    expect((await screen.findByRole("alert")).textContent).toContain("Couldn’t save the note");
    expect(screen.queryByText("Couldn’t save your note")).toBeNull();
    expect(screen.getByText("Earlier message")).toBeTruthy();
  });

  it.each(["closes it", "signs out"])("keeps the note of a removed excerpt in a message until the person %s", async (how) => {
    const text = "Long note ".repeat(40).trim();
    const writeText = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal("navigator", { clipboard: { writeText } });
    let fail!: () => void;
    vi.mocked(api.patchFavorite).mockImplementationOnce(() => new Promise((_, reject) => {
      fail = () => reject(new ApiError({ message: "Favorite not found.", status: 404 }));
    }));
    const client = new QueryClient();
    const page = (open: boolean) => (
      <QueryClientProvider client={client}>
        <MemoryRouter>
          <FavoritesProvider>{open && <SavedExcerpts />}</FavoritesProvider>
          <Toaster />
        </MemoryRouter>
      </QueryClientProvider>
    );
    const { rerender } = render(page(true));
    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: text } });
    fireEvent.click(screen.getByRole("button", { name: "Save note" }));
    await waitFor(() => expect(api.patchFavorite).toHaveBeenCalledOnce());
    rerender(page(false));
    vi.useFakeTimers();
    try {
      await act(async () => fail());
      act(() => { toast({ title: "Another message" }); });
      act(() => { vi.advanceTimersByTime(60_000); });
      const message = screen.getByText(/Your note was/).textContent!;
      expect(message.length).toBeLessThan(200);
      expect(message.endsWith("…")).toBe(true);
      await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Copy note" })); });
      expect(writeText).toHaveBeenCalledExactlyOnceWith(text);
      expect(screen.getByText(/Your note was/)).toBeTruthy();
      if (how === "signs out") {
        auth.id = null;
        rerender(page(false));
      } else fireEvent.click(screen.getAllByRole("button", { name: "Close" }).at(-1)!);
      act(() => { vi.advanceTimersByTime(1000); });
      expect(screen.queryByText(/Your note was/)).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it("gives an unsaved note back when a refresh finds that the excerpt was removed", async () => {
    const { client } = renderPage();
    render(<Toaster />);
    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Ask about the escrow" } });
    vi.mocked(api.listFavorites).mockResolvedValue([]);
    await act(() => client.invalidateQueries({ queryKey: keys.favorites.excerpts("reader") }));
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(screen.getByText(/The item was removed from Favorites\. Your note was:/).textContent).toContain("Ask about the escrow");
    expect(screen.getByRole("button", { name: "Copy note" })).toBeTruthy();
  });

  it("keeps the text for copying when another tab removed the excerpt", async () => {
    vi.mocked(api.patchFavorite).mockRejectedValue(new ApiError({ message: "Favorite not found.", status: 404 }));
    const { client } = renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Copy me" } });
    fireEvent.click(screen.getByRole("button", { name: "Save note" }));
    expect((await screen.findByRole("alert")).textContent)
      .toBe("This item was removed from Favorites, so the note can’t be saved. Copy your text to keep it.");
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Copy me too" } });
    expect(screen.getByRole("alert")).toBeTruthy();
    expect(screen.getByRole("textbox")).toHaveProperty("readOnly", false);
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(await screen.findByRole("link", { name: "find an agreement" })).toBeTruthy();
    expect(client.getQueryData(keys.favorites.list("reader"))).toEqual([]);
  });

  it("saves again without a warning when the newer note is this tab's own, whose answer was lost", async () => {
    vi.mocked(api.patchFavorite)
      .mockRejectedValueOnce(new Error("offline"))
      .mockRejectedValueOnce(new ApiError({
        message: "The note was changed somewhere else.", status: 409, code: "note_conflict",
        bodyText: JSON.stringify({ favorite: { ...excerpt, note: "First" } }),
      }))
      .mockResolvedValueOnce({ favorite: { ...excerpt, note: "First, then more" } });
    renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "First " } });
    fireEvent.click(screen.getByRole("button", { name: "Save note" }));
    expect(await screen.findByRole("alert")).toBeTruthy();
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "First, then more" } });
    const focus = vi.spyOn(HTMLElement.prototype, "focus");
    fireEvent.click(screen.getByRole("button", { name: "Save note" }));
    expect(await screen.findByText("First, then more", { ignore: "textarea" })).toBeTruthy();
    expect(vi.mocked(api.patchFavorite).mock.calls.at(-1)).toEqual(
      ["f1", { note: "First, then more", base_note: "First" }],
    );
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("button", { name: "Edit note" })));
    // The user can have scrolled on while the save ran.
    expect(focus).toHaveBeenLastCalledWith({ preventScroll: true });
    focus.mockRestore();
  });

  it("requires confirmation and removes the favorite only after the server succeeds", async () => {
    vi.mocked(api.deleteFavorite).mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce();
    const { client } = renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Remove" }));
    expect(screen.getByRole("alertdialog").textContent).toContain("from Favorites");
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(api.deleteFavorite).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Remove" }));
    onlineManager.setOnline(false);
    fireEvent.click(screen.getByRole("button", { name: "Remove excerpt" }));
    expect(await screen.findByText(/couldn’t remove/i)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Cancel" })).toHaveProperty("disabled", false);
    expect(client.getQueryData(keys.favorites.list("reader"))).toEqual([excerpt]);
    onlineManager.setOnline(true);
    fireEvent.click(screen.getByRole("button", { name: "Remove excerpt" }));
    expect(await screen.findByRole("link", { name: "find an agreement" })).toBeTruthy();
    expect(api.deleteFavorite).toHaveBeenCalledTimes(2);
    expect(api.deleteFavorite).toHaveBeenCalledWith("f1");
    expect(client.getQueryData(keys.favorites.list("reader"))).toEqual([]);
  });

  it.each(["edit", "delete"])("keeps a confirmed %s when a reconnect refresh arrives late", async (action) => {
    const { client } = renderPage();
    await screen.findByRole("button", { name: "Edit note" });
    let finish!: (rows: api.Favorite[]) => void;
    vi.mocked(api.listFavorites).mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    onlineManager.setOnline(false);
    onlineManager.setOnline(true);
    await waitFor(() => expect(api.listFavorites).toHaveBeenCalledTimes(2));

    const updated = { ...excerpt, note: "Reviewed" };
    if (action === "edit") {
      vi.mocked(api.patchFavorite).mockResolvedValueOnce({ favorite: updated });
      fireEvent.click(screen.getByRole("button", { name: "Edit note" }));
      fireEvent.change(screen.getByRole("textbox"), { target: { value: updated.note } });
      fireEvent.click(screen.getByRole("button", { name: "Save note" }));
      await screen.findByText("Reviewed");
    } else {
      vi.mocked(api.deleteFavorite).mockResolvedValueOnce();
      fireEvent.click(screen.getByRole("button", { name: "Remove" }));
      fireEvent.click(screen.getByRole("button", { name: "Remove excerpt" }));
      await screen.findByRole("link", { name: "find an agreement" });
    }
    await act(async () => finish([excerpt]));
    expect(client.getQueryData(keys.favorites.excerpts("reader"))).toEqual(action === "edit" ? [updated] : []);
  });

  it.each(["edit", "delete"])("keeps a confirmed %s when the reader opens during the write", async (action) => {
    const client = new QueryClient();
    const updated = { ...excerpt, note: "Reviewed" };
    let confirm!: () => void;
    const writing = new Promise<void>(resolve => { confirm = resolve; });
    vi.mocked(api.patchFavorite).mockImplementationOnce(async () => {
      await writing;
      return { favorite: updated };
    });
    vi.mocked(api.deleteFavorite).mockReturnValueOnce(writing);
    function Reader() {
      const list = useSavedExcerpts("reader", "a1");
      useSavedExcerpts("reader", "unrelated");
      return <span>{list.data ? list.data[0]?.note ?? "Empty" : "Loading"}</span>;
    }
    const page = (reader: boolean) => (
      <QueryClientProvider client={client}>
        <MemoryRouter><FavoritesProvider>{reader ? <Reader /> : <SavedExcerpts />}</FavoritesProvider></MemoryRouter>
      </QueryClientProvider>
    );
    const { rerender } = render(page(false));
    if (action === "edit") {
      fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
      fireEvent.change(screen.getByRole("textbox"), { target: { value: updated.note } });
      fireEvent.click(screen.getByRole("button", { name: "Save note" }));
      await waitFor(() => expect(api.patchFavorite).toHaveBeenCalledOnce());
    } else {
      fireEvent.click(await screen.findByRole("button", { name: "Remove" }));
      fireEvent.click(screen.getByRole("button", { name: "Remove excerpt" }));
      await waitFor(() => expect(api.deleteFavorite).toHaveBeenCalledOnce());
    }
    let finishRead!: () => void;
    const reading = new Promise<void>(resolve => { finishRead = resolve; });
    vi.mocked(api.listFavorites).mockImplementation(async () => {
      await reading;
      return [excerpt];
    });
    rerender(page(true));
    await waitFor(() => expect(api.listFavorites).toHaveBeenCalledTimes(3));
    vi.mocked(api.listFavorites).mockResolvedValue(action === "edit" ? [updated] : []);
    await act(async () => confirm());
    await waitFor(() => expect(client.isMutating()).toBe(0));
    await act(async () => finishRead());
    expect(await screen.findByText(action === "edit" ? "Reviewed" : "Empty")).toBeTruthy();
    expect(api.listFavorites).toHaveBeenCalledTimes(4);
    expect(api.listFavorites).toHaveBeenLastCalledWith("excerpt", "a1");
  });

  it("keeps a late save from changing another account's note or draft", async () => {
    let finish!: (value: { favorite: api.Favorite }) => void;
    vi.mocked(api.patchFavorite).mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    const { client, refresh } = renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "First account" } });
    fireEvent.click(screen.getByRole("button", { name: "Save note" }));
    await waitFor(() => expect(api.patchFavorite).toHaveBeenCalledOnce());
    auth.id = "other";
    const other = { ...excerpt, note: "Other note" };
    vi.mocked(api.listFavorites).mockResolvedValueOnce([other]);
    refresh();
    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Other draft" } });
    await act(async () => finish({ favorite: { ...excerpt, note: "First account" } }));
    expect(screen.getByRole("textbox")).toHaveProperty("value", "Other draft");
    expect(client.getQueryData(keys.favorites.excerpts("other"))).toEqual([other]);
    expect(client.getQueryData(keys.favorites.excerpts("reader"))).toBeUndefined();
  });

  it("clears private drafts, filters and cached excerpts on an account change", async () => {
    auth.id = null;
    const { client, refresh } = renderPage();
    expect(api.listFavorites).not.toHaveBeenCalled();
    auth.id = "reader";
    refresh();
    fireEvent.change(await screen.findByRole("searchbox"), { target: { value: "dates" } });
    fireEvent.click(screen.getByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Private draft" } });
    auth.id = "other";
    vi.mocked(api.listFavorites).mockResolvedValueOnce([
      { ...excerpt, note: null, context: { quote: "Another reader" } },
    ]);
    refresh();
    expect(screen.queryByDisplayValue("Private draft")).toBeNull();
    expect(await screen.findByText("Another reader")).toBeTruthy();
    expect(screen.queryByDisplayValue("dates")).toBeNull();
    await waitFor(() => expect(client.getQueryData(keys.favorites.excerpts("reader"))).toBeUndefined());
  });

  it("offers a retry after a failed load and a path to search when empty", async () => {
    vi.mocked(api.listFavorites).mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce([]);
    renderPage();
    expect(screen.getByText("Loading excerpts…")).toBeTruthy();
    fireEvent.click(await screen.findByRole("button", { name: "Try again" }));
    expect((await screen.findByRole("link", { name: "find an agreement" })).getAttribute("href")).toBe("/search");
  });
});
