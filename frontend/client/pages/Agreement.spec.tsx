// @vitest-environment jsdom
import { QueryClientProvider, onlineManager } from "@tanstack/react-query";
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Toaster } from "@/components/ui/toaster";
import { authFetch } from "@/lib/auth-fetch";
import { createQueryClient } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";
import AgreementPage from "./Agreement";

const ID = "0aa96f83-4962-5fc5-9031-8aa052aa0986";
const agreement = {
  target: "Target", acquirer: "Acme",
  xml: '<document><body><section uuid="s1" title="Section 1.1"><text>Buyer agrees.</text></section></body></document>',
};
const mocks = vi.hoisted(() => ({ user: null as { id: string } | null, listFavorites: vi.fn() }));
// It has its own spec, and would add a request here.
vi.mock("@/components/reader/AboutAgreement", () => ({
  AboutAgreement: ({ agreementUuid }: { agreementUuid: string }) => <p>About {agreementUuid}</p>,
}));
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
  const client = createQueryClient();
  render(
    <MemoryRouter initialEntries={["/agreements/" + id]}>
      <QueryClientProvider client={client}>
        <Routes><Route path="/agreements/:agreementUuid" element={<AgreementPage />} /></Routes>
      </QueryClientProvider>
    </MemoryRouter>,
  );
  return client;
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
  onlineManager.setOnline(true);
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

it("shows the deal's details after the text, and its name in the title", async () => {
  serve();
  openPage();
  expect(await screen.findByText(`About ${ID}`)).toBeTruthy();
  await waitFor(() => expect(document.title).toMatch(/ agreement( \(\d{4}\))? \| Pandects$/));
});

it.each(["not-an-id", "00000000-0000-4000-8000-00000000000"])("opens the agreement when the section id in the link is damaged: %s", async (focus) => {
  serve();
  render(<Toaster />);
  openPage(`${ID}?focusSectionUuid=${focus}`);
  expect(await screen.findByText("Buyer agrees.")).toBeTruthy();
  expect(await screen.findByText("This section is no longer in this agreement.")).toBeTruthy();
  expect(vi.mocked(authFetch).mock.calls.filter(([url]) => String(url).includes("focus_section_uuid"))).toEqual([]);
});

describe("offline", () => {
  const goOffline = () => {
    onlineManager.setOnline(false);
    vi.mocked(authFetch).mockRejectedValue(new TypeError("Failed to fetch"));
  };

  it("says that an agreement cannot load, and loads it when the connection returns", async () => {
    goOffline();
    openPage();
    expect(await screen.findByRole("button", { name: /try again|retry/i }, { timeout: 4000 })).toBeTruthy();
    serve();
    act(() => onlineManager.setOnline(true));
    expect(await screen.findByText("Buyer agrees.")).toBeTruthy();
  });

  it("keeps the open text when a refresh fails", async () => {
    serve();
    const client = openPage();
    await screen.findByText("Buyer agrees.");
    goOffline();
    const key = keys.agreement.detail(ID, undefined);
    await act(() => client.refetchQueries({ queryKey: key }));
    await waitFor(() => expect(client.getQueryState(key)?.status).toBe("error"), { timeout: 4000 });
    expect(screen.getByText("Buyer agrees.")).toBeTruthy();
  });
});
