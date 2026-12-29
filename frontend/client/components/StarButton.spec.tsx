// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeAll, beforeEach, expect, it, vi } from "vitest";
import { FavoritesProvider } from "@/contexts/FavoritesContext";
import * as favoritesApi from "@/lib/favorites-api";
import { keys } from "@/lib/query-keys";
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
  createTag: vi.fn(),
  getFavoriteTags: vi.fn(),
  setFavoriteTags: vi.fn(),
  patchFavorite: vi.fn(),
  upsertFavorite: vi.fn(),
  deleteFavorite: vi.fn(),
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

function show(element = <StarButton itemType="section" itemUuid="s" />, client = new QueryClient()) {
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <FavoritesProvider>{element}</FavoritesProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
  return client;
}

function editStar() {
  fireEvent.keyDown(screen.getByRole("button", { name: /^(Add to favorites|Edit favorite)/ }), {
    key: "Enter", shiftKey: true,
  });
}

it("loads catalogs only on edit and keeps the saved tag and draft note through a retry", async () => {
  api.listTags.mockRejectedValueOnce(new Error("down"));
  api.listFavoriteProjects.mockRejectedValueOnce(new Error("down"));
  show(undefined, new QueryClient({ defaultOptions: { queries: { retry: false } } }));
  await screen.findByRole("button", { pressed: true });
  expect(api.listTags).not.toHaveBeenCalled();
  expect(api.listFavoriteProjects).not.toHaveBeenCalled();
  editStar();
  const note = await screen.findByDisplayValue(existing.note!);
  fireEvent.change(note, { target: { value: "New draft" } });
  await screen.findByText("Couldn’t load tags.");
  expect(screen.getByLabelText("Remove tag Compare")).toBeTruthy();
  expect(screen.queryByText("No tags selected.")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Retry tags" }));
  await waitFor(() => expect(screen.queryByText("Couldn’t load tags.")).toBeNull());
  expect(api.listTags).toHaveBeenCalledTimes(2);
  expect(api.listFavoriteProjects).toHaveBeenCalledOnce();
  expect(screen.getByRole("button", { name: "Retry projects" })).toBeTruthy();
  expect(screen.getByDisplayValue("New draft")).toBeTruthy();
});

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

async function startTag(name: string) {
  type Created = Awaited<ReturnType<typeof api.createTag>>;
  let resolve!: (result: Created) => void;
  let reject!: (error: Error) => void;
  api.createTag.mockReturnValueOnce(new Promise<Created>((done, fail) => { resolve = done; reject = fail; }));
  fireEvent.click(await screen.findByRole("button", { name: "Edit tags" }));
  fireEvent.change(screen.getByLabelText("New tag name"), { target: { value: name } });
  fireEvent.click(screen.getByRole("button", { name: "Create" }));
  fireEvent.click(await screen.findByRole("button", { name: "Done" }));
  return {
    finish: (id: string) => resolve({
      tag: { id, name, color: "blue", created_at: null }, created: true,
    }),
    fail: () => reject(new Error("offline")),
  };
}

it("waits for a new tag after Done before saving with the button or Enter", async () => {
  show();
  editStar();
  const creation = await startTag("Review");
  fireEvent.click(screen.getByRole("button", { name: "Remove tag Compare" }));
  const note = screen.getByRole("textbox", { name: "Favorite note" });
  fireEvent.change(note, { target: { value: "Updated note" } });
  expect(screen.getByRole("button", { name: "Save" })).toHaveProperty("disabled", true);
  fireEvent.keyDown(note, { key: "Enter" });
  expect(api.patchFavorite).not.toHaveBeenCalled();
  expect(api.setFavoriteTags).not.toHaveBeenCalled();
  await act(async () => creation.finish("new"));
  expect(await screen.findByRole("button", { name: "Remove tag Review" })).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Remove tag Compare" })).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(api.setFavoriteTags).toHaveBeenCalledExactlyOnceWith("f", ["new"]));
  expect(api.patchFavorite).toHaveBeenCalledExactlyOnceWith("f", { note: "Updated note" });
});

it("ignores a canceled editor's late tag without unlocking a newer draft", async () => {
  show();
  editStar();
  const canceled = await startTag("Earlier");
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
  editStar();
  expect(await screen.findByRole("button", { name: "Save" })).toHaveProperty("disabled", false);
  const current = await startTag("Review");
  await act(async () => canceled.finish("old"));
  expect(screen.queryByRole("button", { name: "Remove tag Earlier" })).toBeNull();
  expect(screen.getByRole("button", { name: "Save" })).toHaveProperty("disabled", true);
  await act(async () => current.finish("new"));
  fireEvent.keyDown(screen.getByRole("textbox", { name: "Favorite note" }), { key: "Enter" });
  await waitFor(() => expect(api.setFavoriteTags).toHaveBeenCalledExactlyOnceWith("f", ["t", "new"]));
});

it("can still save the note if tag creation fails", async () => {
  show();
  editStar();
  const creation = await startTag("Review");
  const note = screen.getByRole("textbox", { name: "Favorite note" });
  fireEvent.change(note, { target: { value: "Keep this draft" } });
  await act(async () => creation.fail());
  fireEvent.keyDown(note, { key: "Enter" });
  await waitFor(() => expect(api.patchFavorite).toHaveBeenCalledWith("f", { note: "Keep this draft" }));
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
  await screen.findByRole("button", { name: /^Edit favorite/ });
});

it("keeps notes and tags when a browser double-click outlasts the single-click delay", async () => {
  show();
  const star = await screen.findByRole("button", { pressed: true });
  fireEvent.click(star, { detail: 1 });
  await screen.findByRole("textbox", { name: "Favorite note" });
  fireEvent.click(star, { detail: 2 });
  fireEvent.doubleClick(star);
  expect(api.deleteFavorite).not.toHaveBeenCalled();
  expect(api.upsertFavorite).not.toHaveBeenCalled();
  expect(await screen.findByRole("textbox", { name: "Favorite note" })).toHaveProperty("value", existing.note);
  expect(await screen.findByRole("button", { name: "Remove tag Compare" })).toBeTruthy();
});

it("requires explicit confirmation to remove a saved favorite", async () => {
  const client = show();
  const list = keys.favorites.list("u1");
  client.setQueryData(list, [existing]);
  fireEvent.click(await screen.findByRole("button", { pressed: true }));
  fireEvent.click(await screen.findByRole("button", { name: "Remove favorite" }));
  expect(api.deleteFavorite).not.toHaveBeenCalled();
  expect(client.getQueryData(list)).toEqual([existing]);
  fireEvent.keyDown(screen.getByRole("alertdialog"), { key: "Escape" });
  expect(screen.getByRole("textbox", { name: "Favorite note" })).toHaveProperty("value", existing.note);
  fireEvent.click(screen.getByRole("button", { name: "Remove favorite" }));
  fireEvent.click(screen.getByRole("button", { name: "Remove from favorites" }));
  await waitFor(() => expect(api.deleteFavorite).toHaveBeenCalledWith("f"));
  await screen.findByRole("button", { pressed: false });
  await waitFor(() => expect(client.getQueryData(list)).toEqual([]));
  expect(screen.queryByRole("alertdialog")).toBeNull();
});
