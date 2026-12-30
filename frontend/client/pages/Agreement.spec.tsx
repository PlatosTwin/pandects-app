// @vitest-environment jsdom
import { QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { authFetch } from "@/lib/auth-fetch";
import { createQueryClient } from "@/lib/query-client";
import AgreementPage from "./Agreement";

const ID = "0aa96f83-4962-5fc5-9031-8aa052aa0986";
const agreement = {
  target: "Target", acquirer: "Acme",
  xml: '<document><body><section uuid="s1" title="Section 1.1"><text>Buyer agrees.</text></section></body></document>',
};
const mocks = vi.hoisted(() => ({ user: null as { id: string } | null, listFavorites: vi.fn() }));
vi.mock("@/lib/auth-fetch", () => ({ authFetch: vi.fn() }));
vi.mock("@/hooks/use-auth", () => ({ useAuth: () => ({ user: mocks.user }) }));
vi.mock("@/hooks/use-taxonomy", () => ({ useTaxonomy: () => ({ taxonomyTree: null }) }));
vi.mock("@/hooks/use-transaction-chart", () => ({ useTransactionChart: () => ({}) }));
vi.mock("@/lib/favorites-api", async (original) => ({
  ...(await original<typeof import("@/lib/favorites-api")>()), listFavorites: mocks.listFavorites,
}));
vi.mock("@/contexts/FavoritesContext", () => ({
  useFavorites: () => ({ ensureLoaded: () => {}, isStarred: () => false, noteDrafts: { items: new Map() } }),
}));
vi.mock("@/components/StarButton", () => ({ StarButton: () => null }));
vi.mock("@/components/FlagAsInaccurateButton", () => ({ FlagAsInaccurateButton: () => null }));

function serve() {
  vi.mocked(authFetch).mockImplementation(async (url) => {
    const path = String(url);
    if (path.includes("/reader-index")) return new Response(null, { status: 404 });
    return Response.json(path.includes("/sections") ? { results: [] } : agreement);
  });
}

function openPage(id = ID) {
  render(
    <MemoryRouter initialEntries={["/agreements/" + id]}>
      <QueryClientProvider client={createQueryClient()}>
        <Routes><Route path="/agreements/:agreementUuid" element={<AgreementPage />} /></Routes>
      </QueryClientProvider>
    </MemoryRouter>,
  );
}

beforeEach(() => {
  mocks.user = null;
  mocks.listFavorites.mockReset().mockResolvedValue([]);
  vi.mocked(authFetch).mockReset();
  vi.stubGlobal("scrollTo", vi.fn());
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("shows saved excerpts when the URL has the id in uppercase", async () => {
  mocks.user = { id: "reader" };
  mocks.listFavorites.mockResolvedValue([{
    id: "fav", item_uuid: "item", agreement_uuid: ID, context: { section_uuid: "s1", quote: "Buyer agrees." },
  }]);
  serve();
  openPage(ID.toUpperCase());
  expect(await screen.findByRole("button", { name: "Saved excerpts (1)" })).toBeTruthy();
});
