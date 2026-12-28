// @vitest-environment jsdom
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

import type { Favorite } from "@/lib/favorites-api";

const mocks = vi.hoisted(() => ({ toast: vi.fn() }));

vi.mock("@/hooks/use-auth", () => ({
  useAuth: () => ({ status: "authenticated", user: { id: "u1", email: "a@example.com" } }),
}));
vi.mock("@/hooks/use-toast", () => ({ useToast: () => ({ toast: mocks.toast }) }));
vi.mock("@/lib/favorites-api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/favorites-api")>()),
  listFavorites: vi.fn(),
  patchFavorite: vi.fn(),
  listFavoriteProjects: vi.fn(async () => []),
}));
vi.mock("@/components/favorites/api", () => ({
  fetchAgreementMetadataBatch: vi.fn(async () => ({})),
  fetchSectionDetailsBatch: vi.fn(async () => ({})),
}));

import * as favoritesApi from "@/lib/favorites-api";
import { FavoritesProvider } from "@/contexts/FavoritesContext";
import FavoritesPage from "./Favorites";

const api = vi.mocked(favoritesApi);

function fav(overrides: Partial<Favorite>): Favorite {
  return {
    id: "f",
    project_id: "p1",
    project_ids: [],
    item_type: "section",
    item_uuid: "item",
    note: null,
    context: null,
    created_at: null,
    updated_at: null,
    agreement_uuid: null,
    tags: [],
    ...overrides,
  };
}

async function renderPage() {
  const client = new QueryClient();
  render(
    createElement(
      QueryClientProvider,
      { client },
      createElement(
        MemoryRouter,
        null,
        createElement(FavoritesProvider, null, createElement(FavoritesPage)),
      ),
    ),
  );
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 20));
  });
  return client;
}

beforeAll(() => {
  globalThis.ResizeObserver ??= class {
    observe() {}
    unobserve() {}
    disconnect() {}
  } as unknown as typeof ResizeObserver;
});

beforeEach(() => {
  api.listFavorites.mockReset();
});

afterEach(() => {
  cleanup();
  mocks.toast.mockReset();
});

describe("Favorites page", () => {
  it("loads the list once and fills an empty project_ids from project_id", async () => {
    api.listFavorites.mockResolvedValue([
      fav({ id: "a", item_uuid: "s1" }),
      fav({ id: "b", item_type: "agreement", item_uuid: "agr-2" }),
    ]);
    const client = await renderPage();

    expect(api.listFavorites).toHaveBeenCalledTimes(1);
    expect(screen.getByText("2 of 2 shown")).toBeTruthy();
    const cached = client.getQueryData<Favorite[]>(["favorites", "list", "u1"]);
    expect(cached?.map((row) => row.project_ids)).toEqual([["p1"], ["p1"]]);
  });

  it("keeps no list in the cache after the page closes", async () => {
    api.listFavorites.mockResolvedValue([fav({ id: "a", item_uuid: "s1" })]);
    const client = await renderPage();
    expect(client.getQueryData(["favorites", "list", "u1"])).toBeDefined();

    cleanup();
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    expect(client.getQueryData(["favorites", "list", "u1"])).toBeUndefined();
  });

  it("filters by the type tab", async () => {
    api.listFavorites.mockResolvedValue([
      fav({ id: "a", item_uuid: "s1" }),
      fav({ id: "b", item_type: "agreement", item_uuid: "agr-2" }),
    ]);
    await renderPage();

    const dealsTab = screen.getAllByRole("tab").find((tab) => tab.textContent?.startsWith("Deal"));
    expect(dealsTab).toBeTruthy();
    fireEvent.mouseDown(dealsTab!);
    fireEvent.click(dealsTab!);
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(screen.getByText("1 of 2 shown")).toBeTruthy();
  });

  it("shows a complete excerpt, links to its source section and edits its separate note", async () => {
    const quote = "The parties agree that\n" + "this clause shall survive. ".repeat(12) + "<end>";
    const excerpt = fav({
      id: "excerpt",
      item_type: "excerpt",
      item_uuid: "selection-id",
      agreement_uuid: "agr-1",
      context: {
        agreement_uuid: "agr-1",
        section_uuid: "sec-1",
        section_title: "Survival",
        target: "Acme",
        quote,
      },
      note: "Compare",
      tags: [{ id: "tag", name: "Review", color: "amber" }],
    });
    api.listFavorites.mockResolvedValue([fav({ id: "a" }), excerpt]);
    api.patchFavorite.mockResolvedValueOnce({ favorite: { ...excerpt, note: "Reviewed" } });
    await renderPage();
    const tab = screen.getByRole("tab", { name: "Excerpts (1)" });
    fireEvent.mouseDown(tab);
    fireEvent.click(tab);
    expect(await screen.findByText("1 of 2 shown")).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Acme" })).toBeTruthy();
    expect(screen.getByText("Survival")).toBeTruthy();
    expect(screen.getByRole("blockquote").textContent).toBe(quote);
    expect(screen.getByText("Review")).toBeTruthy();
    expect(screen.getByRole("link", { name: "Open" }).getAttribute("href")).toBe(
      "/agreements/agr-1?from=%2Ffavorites&focusSectionUuid=sec-1",
    );
    fireEvent.click(screen.getByText("Compare"));
    fireEvent.change(screen.getByRole("textbox", { name: "Note for Acme" }), {
      target: { value: "Reviewed" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(await screen.findByText("Reviewed")).toBeTruthy();
    expect(api.patchFavorite).toHaveBeenCalledWith("excerpt", { note: "Reviewed" });
    fireEvent.click(screen.getByRole("button", { name: "Remove favorite" }));
    expect(screen.getByRole("alertdialog").textContent).toContain("Saved excerpts");
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.getByRole("blockquote").textContent).toBe(quote);
  });

  it("shows one toast and an empty list when loading fails", async () => {
    api.listFavorites.mockRejectedValue(new Error("down"));
    await renderPage();

    expect(api.listFavorites).toHaveBeenCalledTimes(1);
    expect(mocks.toast).toHaveBeenCalledTimes(1);
    expect(mocks.toast).toHaveBeenCalledWith({
      title: "Couldn't load favorites",
      variant: "destructive",
    });
    expect(screen.getByText("0 of 0 shown")).toBeTruthy();
  });
});
