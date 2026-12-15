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
