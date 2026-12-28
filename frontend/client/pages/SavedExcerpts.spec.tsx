// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { FavoritesProvider } from "@/contexts/FavoritesContext";
import * as api from "@/lib/favorites-api";
import { keys } from "@/lib/query-keys";
import SavedExcerpts from "./SavedExcerpts";

const auth = vi.hoisted(() => ({ id: "reader" as string | null }));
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
  vi.resetAllMocks();
  vi.unstubAllGlobals();
});

describe("Saved excerpts", () => {
  it("keeps the full text out of the source URL, copies only the quote and searches locally", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal("navigator", { clipboard: { writeText } });
    renderPage();
    const source = await screen.findByRole("link", { name: "Acme — Buyer Survival" });
    expect(source.getAttribute("href")).toBe(
      "/agreements/a1?from=%2Faccount%2Fexcerpts&focusSectionUuid=s1",
    );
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

  it("keeps failed edits, then updates the note in both lists", async () => {
    const updated = { ...excerpt, note: "Reviewed" };
    vi.mocked(api.patchFavorite)
      .mockRejectedValueOnce(new Error("offline"))
      .mockResolvedValueOnce({ favorite: updated })
      .mockResolvedValueOnce({ favorite: { ...excerpt, note: null } });
    const { client } = renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: " Reviewed " } });
    fireEvent.click(screen.getByRole("button", { name: "Save note" }));
    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.getByRole("textbox")).toHaveProperty("value", " Reviewed ");
    fireEvent.click(screen.getByRole("button", { name: "Save note" }));
    expect(await screen.findByText("Reviewed")).toBeTruthy();
    expect(api.patchFavorite).toHaveBeenCalledWith("f1", { note: "Reviewed" });
    expect(client.getQueryData(keys.favorites.list("reader"))).toEqual([updated]);

    fireEvent.click(screen.getByRole("button", { name: "Edit note" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "  " } });
    fireEvent.click(screen.getByRole("button", { name: "Save note" }));
    expect(await screen.findByRole("button", { name: "Add note" })).toBeTruthy();
    expect(api.patchFavorite).toHaveBeenLastCalledWith("f1", { note: null });
  });

  it("requires confirmation and removes the favorite only after the server succeeds", async () => {
    vi.mocked(api.deleteFavorite).mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce();
    const { client } = renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Remove" }));
    expect(screen.getByRole("alertdialog").textContent).toContain("from Favorites");
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(api.deleteFavorite).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Remove" }));
    fireEvent.click(screen.getByRole("button", { name: "Remove excerpt" }));
    expect(await screen.findByText(/couldn’t remove/i)).toBeTruthy();
    expect(client.getQueryData(keys.favorites.list("reader"))).toEqual([excerpt]);
    fireEvent.click(screen.getByRole("button", { name: "Remove excerpt" }));
    expect(await screen.findByRole("link", { name: "find an agreement" })).toBeTruthy();
    expect(api.deleteFavorite).toHaveBeenCalledWith("f1");
    expect(client.getQueryData(keys.favorites.list("reader"))).toEqual([]);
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
