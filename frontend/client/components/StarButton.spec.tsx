// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeAll, beforeEach, expect, it, vi } from "vitest";
import { FavoritesProvider } from "@/contexts/FavoritesContext";
import * as favoritesApi from "@/lib/favorites-api";
import { SectionActions } from "./reader/SectionActions";
import { StarButton } from "./StarButton";
import { DOUBLE_CLICK_MS } from "./use-star-gestures";

const mocks = vi.hoisted(() => ({ toast: vi.fn() }));
vi.mock("@/hooks/use-auth", () => ({
  useAuth: () => ({ status: "authenticated", user: { id: "u1" } }),
}));
vi.mock("@/hooks/use-toast", () => ({ useToast: () => ({ toast: mocks.toast }) }));
vi.mock("./FlagAsInaccurateButton", () => ({ FlagAsInaccurateButton: () => null }));
vi.mock("@/lib/favorites-api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/favorites-api")>()),
  favoritesExists: vi.fn(),
  listFavorites: vi.fn(),
  listFavoriteProjects: vi.fn(async () => []),
  listTags: vi.fn(),
  getFavoriteTags: vi.fn(),
  setFavoriteTags: vi.fn(),
  patchFavorite: vi.fn(),
  upsertFavorite: vi.fn(),
}));

const api = vi.mocked(favoritesApi);
const existing: favoritesApi.Favorite = {
  id: "f",
  item_type: "section",
  item_uuid: "s",
  agreement_uuid: "a",
  project_id: "p",
  project_ids: ["p"],
  note: "Use for the next review.",
  tags: [{ id: "t", name: "Compare", color: "blue" }],
  context: null,
  created_at: null,
  updated_at: null,
};

beforeAll(() => {
  globalThis.ResizeObserver ??= class {
    observe() {}
    unobserve() {}
    disconnect() {}
  } as unknown as typeof ResizeObserver;
});
beforeEach(() => {
  vi.clearAllMocks();
  api.favoritesExists.mockResolvedValue({ s: "f" });
  api.listFavorites.mockResolvedValue([existing]);
  api.listTags.mockResolvedValue(existing.tags);
  api.getFavoriteTags.mockResolvedValue(existing.tags);
  api.setFavoriteTags.mockResolvedValue([]);
  api.patchFavorite.mockResolvedValue({ favorite: existing });
});
afterEach(cleanup);

function show(element = <StarButton itemType="section" itemUuid="s" />) {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>
        <FavoritesProvider>{element}</FavoritesProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

function editStar() {
  fireEvent.keyDown(screen.getByRole("button", { name: /^(Add to|Remove from) favorites/ }), {
    key: "Enter", shiftKey: true,
  });
}

it("checks a still-loading star before a click can reset its saved project", async () => {
  api.favoritesExists.mockImplementationOnce(() => new Promise(() => {}));
  show();
  vi.useFakeTimers();
  try {
    fireEvent.click(screen.getByRole("button", { pressed: false }));
    await act(() => vi.advanceTimersByTimeAsync(DOUBLE_CLICK_MS));
    expect(api.upsertFavorite).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { pressed: true })).toBeTruthy();
  } finally {
    vi.useRealTimers();
  }
});

it("preserves a saved note when editing tags before the star lookup finishes", async () => {
  api.favoritesExists.mockImplementationOnce(() => new Promise(() => {}));
  show();
  editStar();
  const note = await screen.findByRole<HTMLTextAreaElement>("textbox", { name: "Favorite note" });
  await waitFor(() => expect(note.value).toBe(existing.note));
  expect(api.listFavorites).toHaveBeenCalledWith("section");
  expect(api.upsertFavorite).not.toHaveBeenCalled();
  fireEvent.click(await screen.findByRole("button", { name: "Remove tag Compare" }));
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(api.setFavoriteTags).toHaveBeenCalledWith("f", []));
  expect(api.patchFavorite).not.toHaveBeenCalled();
});

it("clears an existing note only on request and leaves the project and tags untouched", async () => {
  api.getFavoriteTags.mockImplementationOnce(() => new Promise(() => {}));
  show();
  await screen.findByRole("button", { pressed: true });
  editStar();
  const note = await screen.findByDisplayValue(existing.note!);
  fireEvent.change(note, { target: { value: "" } });
  expect(fireEvent.keyDown(note, { key: "Enter", shiftKey: true })).toBe(true);
  expect(api.patchFavorite).not.toHaveBeenCalled();
  fireEvent.keyDown(note, { key: "Enter" });
  await waitFor(() => expect(api.patchFavorite).toHaveBeenCalledWith("f", { note: null }));
  expect(api.setFavoriteTags).not.toHaveBeenCalled();
});

it("does not create or overwrite a favorite if its details fail to load", async () => {
  api.listFavorites.mockRejectedValue(new Error("offline"));
  show();
  editStar();
  await waitFor(() => expect(mocks.toast).toHaveBeenCalledWith(expect.objectContaining({ variant: "destructive" })));
  expect(screen.queryByRole("button", { name: "Save" })).toBeNull();
  expect(api.upsertFavorite).not.toHaveBeenCalled();
  expect(api.patchFavorite).not.toHaveBeenCalled();
});

it("keeps the draft on a failed tag save and retries only the unfinished edit", async () => {
  api.setFavoriteTags.mockRejectedValueOnce(new Error("offline"));
  show();
  editStar();
  const note = await screen.findByDisplayValue(existing.note!);
  fireEvent.change(note, { target: { value: "Recheck at signing." } });
  fireEvent.click(await screen.findByRole("button", { name: "Remove tag Compare" }));
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.toast).toHaveBeenCalledWith(expect.objectContaining({ variant: "destructive" })));
  expect(screen.getByDisplayValue("Recheck at signing.")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.toast).toHaveBeenCalledWith({ title: "Saved" }));
  expect(api.setFavoriteTags).toHaveBeenCalledTimes(2);
  expect(api.patchFavorite).toHaveBeenCalledExactlyOnceWith("f", { note: "Recheck at signing." });
});

it("does not create a favorite after the editor closes during loading", async () => {
  let finish!: (rows: favoritesApi.Favorite[]) => void;
  api.favoritesExists.mockResolvedValue({});
  api.listFavorites.mockReturnValueOnce(new Promise(resolve => { finish = resolve; }));
  show();
  editStar();
  expect(screen.getByText("Opening…")).toBeTruthy();
  fireEvent.keyDown(document, { key: "Escape" });
  await act(async () => finish([]));
  expect(screen.queryByRole("textbox", { name: "Favorite note" })).toBeNull();
  expect(api.upsertFavorite).not.toHaveBeenCalled();
});

it.each([false, true])("keeps the reader editor open after starring a new section (mobile=%s)", async (isMobile) => {
  api.favoritesExists.mockResolvedValue({});
  api.listFavorites.mockResolvedValue([]);
  api.upsertFavorite.mockResolvedValue({ favorite: { ...existing, note: null, tags: [] }, created: true });
  show(
    <div data-section-heading="">
      <SectionActions agreementUuid="a" sectionUuid="s" title="Terms" getText={() => ""}
        starContext={{}} isMobile={isMobile} />
    </div>,
  );
  if (isMobile) {
    fireEvent.click(screen.getByRole("button", { name: "Actions for Terms" }));
  } else {
    fireEvent.focusIn(screen.getByRole("button", { name: "Copy link to Terms" }));
  }
  await act(async () => editStar());
  await waitFor(() => expect(api.upsertFavorite).toHaveBeenCalledTimes(1));
  const note = await screen.findByRole("textbox", { name: "Favorite note" });
  fireEvent.change(note, { target: { value: "Check this clause." } });
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(api.patchFavorite).toHaveBeenCalledWith("f", { note: "Check this clause." }));
  await screen.findByRole("button", { name: /^Remove from favorites/ });
});
