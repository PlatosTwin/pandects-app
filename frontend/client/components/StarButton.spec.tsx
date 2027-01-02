// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Activity, cloneElement, useState } from "react";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeAll, beforeEach, expect, it, vi } from "vitest";
import { FavoritesProvider, useFavorites } from "@/contexts/FavoritesContext";
import { ApiError } from "@/lib/api/client";
import * as favoritesApi from "@/lib/favorites-api";
import { keys } from "@/lib/query-keys";
import { hasUnsavedText } from "@/lib/unsaved-text";
import { SectionActions } from "./reader/SectionActions";
import { FavoriteRow } from "./favorites/FavoriteRow";
import { setFavoriteProjects } from "./favorites/api";
import { StarButton } from "./StarButton";
import { Toaster } from "./ui/toaster";
import { DOUBLE_CLICK_MS } from "./use-star-gestures";

const mocks = vi.hoisted(() => ({ toast: vi.fn(), userId: "u1" }));
vi.mock("@/hooks/use-auth", () => ({
  useAuth: () => ({ status: "authenticated", user: mocks.userId ? { id: mocks.userId } : null }),
}));
vi.mock("@/hooks/use-taxonomy", () => ({ useTaxonomy: () => ({}) }));
vi.mock("@/hooks/use-toast", async (importOriginal) => {
  const real = await importOriginal<typeof import("@/hooks/use-toast")>();
  return {
    toast: mocks.toast,
    // The real list, for a test that shows the messages.
    useToast: () => ({ ...real.useToast(), toast: mocks.toast }),
  };
});
vi.mock("./FlagAsInaccurateButton", () => ({ FlagAsInaccurateButton: () => null }));
vi.mock("@/components/favorites/api", () => ({ setFavoriteProjects: vi.fn() }));
vi.mock("@/lib/favorites-api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/favorites-api")>()),
  favoritesExists: vi.fn(),
  listFavorites: vi.fn(),
  listFavoriteProjects: vi.fn(async () => []),
  listTags: vi.fn(),
  createTag: vi.fn(),
  deleteTag: vi.fn(),
  getFavoriteTags: vi.fn(),
  bulkUpdateFavoriteTags: vi.fn(),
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
  mocks.userId = "u1";
  vi.clearAllMocks();
  api.favoritesExists.mockResolvedValue({ s: "f" });
  api.listFavorites.mockResolvedValue([existing]);
  api.listTags.mockResolvedValue(existing.tags);
  api.getFavoriteTags.mockResolvedValue(existing.tags);
  api.bulkUpdateFavoriteTags.mockImplementation(async (favorite_ids, tag_ids, action) => ({
    favorite_ids, tag_ids, action, updated: 1, tags_by_favorite: { f: [] },
  }));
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

function pauseStar(element = <StarButton itemType="section" itemUuid="s" />) {
  const client = new QueryClient();
  const tree = (mode: "visible" | "hidden") => (
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <Activity mode={mode}>
          <FavoritesProvider>{cloneElement(element)}</FavoritesProvider>
        </Activity>
      </MemoryRouter>
    </QueryClientProvider>
  );
  const view = render(tree("visible"));
  return async (whileHidden?: () => void) => {
    view.rerender(tree("hidden"));
    if (whileHidden) await act(async () => whileHidden());
    view.rerender(tree("visible"));
  };
}

it("retries only the unsent tag change if the session check interrupts a save", async () => {
  let finish!: () => void;
  api.patchFavorite.mockReturnValueOnce(new Promise(resolve => {
    finish = () => resolve({ favorite: { ...existing, note: "New" } });
  }));
  const recheck = pauseStar();
  editStar();
  fireEvent.change(await screen.findByLabelText("Favorite note"), { target: { value: "New" } });
  fireEvent.click(screen.getByLabelText("Remove tag Compare"));
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(api.patchFavorite).toHaveBeenCalledOnce());
  await recheck(finish);
  expect(api.bulkUpdateFavoriteTags).not.toHaveBeenCalled();
  expect(mocks.toast).not.toHaveBeenCalledWith(expect.objectContaining({ title: "Saved" }));
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(screen.queryByLabelText("Favorite note")).toBeNull());
  expect(api.patchFavorite).toHaveBeenCalledOnce();
  expect(api.bulkUpdateFavoriteTags).toHaveBeenCalledExactlyOnceWith(["f"], ["t"], "remove", expect.any(Function));
});

// A browser drops focus from a natively disabled button. jsdom does not, so check the attribute.
function expectBusyButKeepsFocus(button: HTMLElement) {
  expect(button).toHaveProperty("disabled", false);
  expect(button.getAttribute("aria-disabled")).toBe("true");
  expect(document.activeElement).toBe(button);
}

it("keeps focus on the star while it saves, ignores a second press and announces the result once", async () => {
  let finish!: () => void;
  api.favoritesExists.mockResolvedValue({});
  api.listFavorites.mockResolvedValue([]);
  api.upsertFavorite.mockReturnValueOnce(new Promise(resolve => {
    finish = () => resolve({ favorite: existing, created: true });
  }));
  show();
  const star = screen.getByRole("button", { name: /^Add to favorites/ });
  star.focus();
  fireEvent.click(star);
  await waitFor(() => expect(api.upsertFavorite).toHaveBeenCalledOnce());
  expectBusyButKeepsFocus(star);
  expect(screen.queryByText("Added to favorites.")).toBeNull();
  fireEvent.click(star);
  fireEvent.keyDown(star, { key: "ArrowDown" });
  await act(() => new Promise(resolve => setTimeout(resolve, DOUBLE_CLICK_MS + 50)));
  expect(api.upsertFavorite).toHaveBeenCalledOnce();
  expect(screen.queryByRole("dialog")).toBeNull();
  await act(async () => finish());
  expect(screen.getAllByText("Added to favorites.")).toHaveLength(1);
  expect(screen.getByText("Added to favorites.").getAttribute("aria-live")).toBe("polite");
  expect(document.activeElement).toBe(star);
  expect(star.getAttribute("aria-disabled")).toBeNull();
});

it("says nothing in the live region when a star fails, because the toast does", async () => {
  api.favoritesExists.mockResolvedValue({});
  api.listFavorites.mockResolvedValue([]);
  api.upsertFavorite.mockRejectedValueOnce(new Error("offline"));
  show();
  fireEvent.click(screen.getByRole("button", { name: /^Add to favorites/ }));
  await waitFor(() => expect(mocks.toast).toHaveBeenCalledOnce());
  expect(screen.queryByText("Added to favorites.")).toBeNull();
});

it("keeps focus on Save in the star editor while it saves", async () => {
  api.patchFavorite.mockReturnValueOnce(new Promise(() => {}));
  show();
  editStar();
  fireEvent.change(await screen.findByLabelText("Favorite note"), { target: { value: "New" } });
  const save = screen.getByRole("button", { name: "Save" });
  save.focus();
  fireEvent.click(save);
  expectBusyButKeepsFocus(save);
  expect(save.closest("fieldset")).toBeNull();
  fireEvent.click(save);
  expect(api.patchFavorite).toHaveBeenCalledOnce();
});

it("reloads a star whose first lookup was interrupted by a session check", async () => {
  let finish!: () => void;
  api.favoritesExists.mockReturnValueOnce(new Promise(resolve => {
    finish = () => resolve({ s: "f" });
  }));
  const recheck = pauseStar();
  await waitFor(() => expect(api.favoritesExists).toHaveBeenCalledOnce());
  await recheck(finish);
  expect(await screen.findByRole("button", { pressed: true })).toBeTruthy();
});

it("unlocks a newly saved star when its account resumes", async () => {
  let finish!: () => void;
  api.favoritesExists.mockResolvedValueOnce({});
  api.upsertFavorite.mockImplementationOnce(async () => {
    await new Promise<void>(resolve => { finish = resolve; });
    return { favorite: existing, created: true };
  });
  const recheck = pauseStar();
  await waitFor(() => expect(api.favoritesExists).toHaveBeenCalledOnce());
  fireEvent.click(screen.getByRole("button", { pressed: false }));
  await waitFor(() => expect(api.upsertFavorite).toHaveBeenCalledOnce());
  await recheck(finish);
  await waitFor(() => expect(screen.getByRole("button", { pressed: true })).toHaveProperty("disabled", false));
});

it("keeps a draft editable through a session check and a failed save", async () => {
  const recheck = pauseStar();
  editStar();
  fireEvent.change(await screen.findByLabelText("Favorite note"), { target: { value: "Keep this draft" } });
  await recheck();
  expect(screen.getByDisplayValue("Keep this draft")).toBeTruthy();
  api.patchFavorite.mockRejectedValueOnce(new Error("offline"));
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.toast).toHaveBeenCalledWith(expect.objectContaining({ title: "Couldn't save" })));
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(screen.queryByLabelText("Favorite note")).toBeNull());
  expect(api.patchFavorite).toHaveBeenCalledTimes(2);
});

it("discards the previous user's editor when the account changes", async () => {
  const recheck = pauseStar();
  editStar();
  fireEvent.change(await screen.findByLabelText("Favorite note"), { target: { value: "Private draft" } });
  mocks.userId = "u2";
  await recheck();
  expect(screen.queryByLabelText("Favorite note")).toBeNull();
  expect(api.patchFavorite).not.toHaveBeenCalled();
});

it("keeps the focus on the star when the user becomes known, and then works for that user", async () => {
  mocks.userId = "";
  const recheck = pauseStar();
  const star = screen.getByRole("button", { name: /^Add to favorites/ });
  mocks.userId = "u1";
  await recheck();
  expect(await screen.findByRole("button", { name: /^Edit favorite/ })).toBe(star);
  editStar();
  expect(await screen.findByLabelText("Favorite note")).toHaveProperty("value", existing.note);
});

it("lets an interrupted open or click start again after a session check", async () => {
  let finish!: (rows: favoritesApi.Favorite[]) => void;
  api.listFavorites.mockReturnValueOnce(new Promise(resolve => { finish = resolve; }));
  const recheck = pauseStar();
  editStar();
  await screen.findByText("Opening…");
  await recheck();
  await act(async () => finish([]));
  expect(screen.queryByText("Opening…")).toBeNull();
  expect(api.upsertFavorite).not.toHaveBeenCalled();
  fireEvent.click(await screen.findByLabelText("Edit favorite"));
  await recheck();
  fireEvent.click(screen.getByLabelText("Edit favorite"));
  expect(await screen.findByLabelText("Favorite note")).toBeTruthy();
  expect(api.listFavorites).toHaveBeenCalledTimes(2);
});

it("skips hidden swatches and shares one tag read per visible favorite as responses arrive", async () => {
  const reads = new Map<string, () => void>();
  api.favoritesExists.mockResolvedValue({ a: "fa", b: "fb", c: "fc" });
  api.getFavoriteTags.mockImplementation((id) => new Promise((resolve) => {
    reads.set(id, () => resolve(existing.tags));
  }));
  show(<>
    <StarButton itemType="section" itemUuid="a" showTagSwatches={false} />
    <StarButton itemType="section" itemUuid="b" />
    <StarButton itemType="section" itemUuid="c" />
    <StarButton itemType="section" itemUuid="c" />
  </>);
  await waitFor(() => expect(reads.size).toBe(2));
  await act(async () => reads.get("fb")!());
  expect(await screen.findByLabelText("Tags: Compare")).toBeTruthy();
  await act(async () => reads.get("fc")!());
  await waitFor(() => expect(screen.getAllByLabelText("Tags: Compare")).toHaveLength(3));
  expect(api.getFavoriteTags).toHaveBeenCalledTimes(2);
});

it("keeps a saved tag removal when a swatch read finishes late", async () => {
  let finish!: () => void;
  api.getFavoriteTags.mockReturnValueOnce(new Promise((resolve) => {
    finish = () => resolve(existing.tags);
  }));
  const client = show();
  await waitFor(() => expect(api.getFavoriteTags).toHaveBeenCalledOnce());
  editStar();
  fireEvent.click(await screen.findByLabelText("Remove tag Compare"));
  fireEvent.click(screen.getByText("Save"));
  await waitFor(() => expect(api.bulkUpdateFavoriteTags).toHaveBeenCalledWith(["f"], ["t"], "remove", expect.any(Function)));
  await act(async () => finish());
  expect(client.getQueryData([...keys.favorites.swatches("u1"), "f"])).toEqual([]);
  expect(screen.queryByLabelText("Tags: Compare")).toBeNull();
});

it("keeps the tag display in sync if a removal completes during a session check", async () => {
  let finish!: () => void;
  api.bulkUpdateFavoriteTags.mockImplementationOnce(async (favorite_ids, tag_ids, action) => {
    await new Promise<void>(resolve => { finish = resolve; });
    return { favorite_ids, tag_ids, action, updated: 1, tags_by_favorite: { f: [] } };
  });
  const recheck = pauseStar();
  await screen.findByLabelText("Tags: Compare");
  editStar();
  fireEvent.click(await screen.findByLabelText("Remove tag Compare"));
  fireEvent.click(screen.getByText("Save"));
  await waitFor(() => expect(api.bulkUpdateFavoriteTags).toHaveBeenCalledOnce());
  await recheck(finish);
  await waitFor(() => expect(screen.queryByLabelText("Favorite note")).toBeNull());
  expect(screen.queryByLabelText("Tags: Compare")).toBeNull();
});

it("ignores a previous account's late swatches for the same star", async () => {
  let finish!: () => void;
  api.getFavoriteTags.mockReturnValueOnce(new Promise((resolve) => {
    finish = () => resolve(existing.tags);
  })).mockResolvedValueOnce([]);
  const client = new QueryClient();
  const tree = () => (
    <QueryClientProvider client={client}>
      <MemoryRouter><FavoritesProvider><StarButton itemType="section" itemUuid="s" /></FavoritesProvider></MemoryRouter>
    </QueryClientProvider>
  );
  const view = render(tree());
  await waitFor(() => expect(api.getFavoriteTags).toHaveBeenCalledOnce());
  mocks.userId = "u2";
  view.rerender(tree());
  await waitFor(() => expect(api.getFavoriteTags).toHaveBeenCalledTimes(2));
  await act(async () => finish());
  expect(client.getQueryData([...keys.favorites.swatches("u1"), "f"])).toBeUndefined();
  expect(client.getQueryData([...keys.favorites.swatches("u2"), "f"])).toEqual([]);
  expect(screen.queryByLabelText("Tags: Compare")).toBeNull();
});

it("reports text as unsaved only once it differs from the saved note", async () => {
  show();
  editStar();
  const note = await screen.findByLabelText("Favorite note");
  expect(hasUnsavedText()).toBe(false);
  fireEvent.change(note, { target: { value: "More to add" } });
  expect(hasUnsavedText()).toBe(true);
  // The closed editor leaves its text in the draft store.
  fireEvent.keyDown(note, { key: "Escape" });
  await waitFor(() => expect(screen.queryByRole("textbox")).toBeNull());
  expect(hasUnsavedText()).toBe(true);
  editStar();
  fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));
  expect(hasUnsavedText()).toBe(false);
});

function showBothEditors(editNote = true) {
  let stored = existing;
  api.listFavorites.mockImplementation(async () => [stored]);
  api.patchFavorite.mockImplementation(async (_, patch) => {
    stored = { ...stored, ...patch, project_id: patch.project_id ?? stored.project_id };
    return { favorite: stored };
  });
  function Editors() {
    const [reader, setReader] = useState(false);
    const { setFavoriteTagsCache } = useFavorites();
    return (
      <>
        <button onClick={() => setReader(!reader)}>{reader ? "Favorites" : "Reader"}</button>
        {reader ? <StarButton itemType="section" itemUuid="s" /> : (
          <FavoriteRow
            userId={mocks.userId} fav={stored} agreement={null} sectionDetails={null}
            selected={false} onSelectChange={vi.fn()} onTagDeleted={vi.fn()} onTagsChanged={setFavoriteTagsCache}
          />
        )}
      </>
    );
  }
  const client = new QueryClient();
  const tree = () => (
    <QueryClientProvider client={client}>
      <MemoryRouter><FavoritesProvider><Editors /></FavoritesProvider></MemoryRouter>
    </QueryClientProvider>
  );
  const view = render(tree());
  if (editNote) {
    fireEvent.click(screen.getByLabelText(/^Edit note/));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Original draft" } });
  }
  return () => view.rerender(tree());
}

it("counts an opened Favorites note as unsaved only once it is changed", () => {
  showBothEditors(false);
  fireEvent.click(screen.getByLabelText(/^Edit note/));
  expect(hasUnsavedText()).toBe(false);
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "Changed" } });
  expect(hasUnsavedText()).toBe(true);
});

const review: favoritesApi.FavoriteTag = { id: "r", name: "Review", color: "amber" };

it("preserves a Favorites tag added while the reader opens an older copy", async () => {
  api.listTags.mockResolvedValue([...existing.tags, review]);
  let finish!: () => void;
  let stored = existing.tags;
  api.bulkUpdateFavoriteTags.mockImplementationOnce((favorite_ids, tag_ids, action) => new Promise(resolve => {
    finish = () => {
      stored = [...stored, review];
      resolve({ favorite_ids, tag_ids, action, updated: 1, tags_by_favorite: { f: stored } });
    };
  })).mockImplementationOnce(async (favorite_ids, tag_ids, action) => {
    stored = stored.filter(tag => !tag_ids.includes(tag.id));
    return { favorite_ids, tag_ids, action, updated: 1, tags_by_favorite: { f: stored } };
  });
  showBothEditors(false);
  fireEvent.click(screen.getByText("Edit tags"));
  fireEvent.click(await screen.findByRole("button", { name: "Review" }));
  await waitFor(() => expect(api.bulkUpdateFavoriteTags).toHaveBeenCalledOnce());
  fireEvent.click(screen.getByText("Done"));
  fireEvent.click(screen.getByText("Reader"));
  editStar();
  const remove = await screen.findByLabelText("Remove tag Compare");
  await act(async () => finish());
  await screen.findByLabelText("Tags: Compare, Review");
  fireEvent.click(remove);
  fireEvent.click(screen.getByText("Save"));
  await screen.findByLabelText("Tags: Review");
  expect(stored).toEqual([review]);
  expect(api.bulkUpdateFavoriteTags.mock.calls).toEqual([
    [["f"], ["r"], "add"],
    [["f"], ["t"], "remove", expect.any(Function)],
  ]);
});

it("retries just the removal after adding a tag and keeps other edits from the response", async () => {
  const other: favoritesApi.FavoriteTag = { id: "o", name: "Other", color: "green" };
  api.listTags.mockResolvedValue([...existing.tags, review, other]);
  api.bulkUpdateFavoriteTags.mockResolvedValueOnce({
    action: "add", favorite_ids: ["f"], tag_ids: ["r"], updated: 1,
    tags_by_favorite: { f: [...existing.tags, review, other] },
  }).mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce({
    action: "remove", favorite_ids: ["f"], tag_ids: ["t"], updated: 1,
    tags_by_favorite: { f: [review, other] },
  });
  show();
  editStar();
  fireEvent.click(await screen.findByText("Edit tags"));
  fireEvent.click(await screen.findByRole("button", { name: "Review" }));
  fireEvent.click(screen.getByText("Done"));
  fireEvent.click(screen.getByLabelText("Remove tag Compare"));
  fireEvent.click(screen.getByText("Save"));
  await waitFor(() => expect(mocks.toast).toHaveBeenCalledWith(expect.objectContaining({ variant: "destructive" })));
  expect(screen.getByLabelText("Remove tag Other")).toBeTruthy();
  fireEvent.click(screen.getByText("Save"));
  await screen.findByLabelText("Tags: Review, Other");
  expect(api.bulkUpdateFavoriteTags.mock.calls).toEqual([
    [["f"], ["r"], "add", expect.any(Function)],
    [["f"], ["t"], "remove", expect.any(Function)],
    [["f"], ["t"], "remove", expect.any(Function)],
  ]);
});

it("does not detach a catalog tag again after deleting it from the editor", async () => {
  api.deleteTag.mockResolvedValueOnce(undefined);
  show();
  editStar();
  fireEvent.click(await screen.findByText("Edit tags"));
  fireEvent.click(await screen.findByLabelText("Delete tag Compare"));
  fireEvent.click(screen.getByRole("button", { name: "Delete tag" }));
  await waitFor(() => expect(screen.queryByLabelText("Remove tag Compare")).toBeNull());
  fireEvent.click(screen.getByText("Save"));
  await waitFor(() => expect(mocks.toast).toHaveBeenCalledWith({ title: "Saved" }));
  expect(api.bulkUpdateFavoriteTags).not.toHaveBeenCalled();
});

it("discards a Favorites draft that the star editor shows on Cancel, and retires it once the note saves even if tags fail", async () => {
  showBothEditors();
  fireEvent.click(screen.getByText("Reader"));
  editStar();
  fireEvent.change(await screen.findByDisplayValue("Original draft"), { target: { value: "Discard" } });
  fireEvent.click(screen.getByText("Cancel"));
  expect(api.patchFavorite).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText("Favorites"));
  expect(screen.queryByRole("textbox")).toBeNull();
  expect(screen.getByText(existing.note!)).toBeTruthy();
  fireEvent.click(screen.getByLabelText(/^Edit note/));
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "Original draft" } });
  fireEvent.click(screen.getByText("Reader"));
  editStar();
  fireEvent.change(await screen.findByDisplayValue("Original draft"), { target: { value: "Final note" } });
  api.bulkUpdateFavoriteTags.mockRejectedValueOnce(new Error("offline"));
  fireEvent.click(screen.getByLabelText("Remove tag Compare"));
  fireEvent.click(screen.getByText("Save"));
  await waitFor(() => expect(mocks.toast).toHaveBeenCalledWith(expect.objectContaining({ variant: "destructive" })));
  fireEvent.click(screen.getByText("Cancel"));
  fireEvent.click(screen.getByText("Favorites"));
  expect(screen.getByText("Final note")).toBeTruthy();
  expect(screen.queryByRole("textbox")).toBeNull();
  expect(api.patchFavorite).toHaveBeenCalledExactlyOnceWith("f", { note: "Final note", base_note: existing.note });
});

const notFound = (name: string) => new ApiError({ message: `${name} not found.`, status: 404 });

it("saves the rest of the tag changes after another session removed a chosen tag and a removed one", async () => {
  const other: favoritesApi.FavoriteTag = { id: "o", name: "Other", color: "green" };
  api.listTags.mockResolvedValueOnce([...existing.tags, review, other]).mockResolvedValueOnce([other]);
  api.bulkUpdateFavoriteTags.mockRejectedValueOnce(notFound("Tag"));
  show();
  editStar();
  fireEvent.click(await screen.findByLabelText("Remove tag Compare"));
  fireEvent.click(screen.getByRole("button", { name: "Add tags" }));
  fireEvent.click(await screen.findByRole("button", { name: "Review" }));
  fireEvent.click(screen.getByRole("button", { name: "Other" }));
  fireEvent.click(screen.getByText("Save"));
  await waitFor(() => expect(screen.queryByLabelText("Remove tag Review")).toBeNull());
  fireEvent.click(screen.getByText("Save"));
  await waitFor(() => expect(mocks.toast).toHaveBeenCalledWith(expect.objectContaining({ title: "Saved" })));
  expect(api.bulkUpdateFavoriteTags.mock.calls).toEqual([[["f"], ["r", "o"], "add", expect.any(Function)], [["f"], ["o"], "add", expect.any(Function)]]);
});

it("goes back to the saved project after another session removed the chosen one", async () => {
  const project = { id: "p", name: "Work", color: "blue", sort_order: 0, is_default: true, created_at: null } as const;
  api.listFavoriteProjects.mockResolvedValueOnce([project, { ...project, id: "old", name: "Old" }]).mockResolvedValueOnce([project]);
  api.patchFavorite.mockRejectedValueOnce(notFound("Project"));
  show();
  editStar();
  Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
  const choice = await screen.findByLabelText("Favorite project");
  await waitFor(() => expect(choice).toHaveProperty("disabled", false));
  fireEvent.keyDown(choice, { key: "ArrowDown" });
  fireEvent.click(await screen.findByRole("option", { name: "Old" }));
  fireEvent.click(screen.getByText("Save"));
  await waitFor(() => expect(choice.textContent).toBe("Work"));
  fireEvent.click(screen.getByText("Save"));
  await waitFor(() => expect(mocks.toast).toHaveBeenCalledWith(expect.objectContaining({ title: "Saved" })));
  expect(api.patchFavorite).toHaveBeenCalledOnce();
});

it("does not send a note again from Favorites after the item was removed", async () => {
  showBothEditors();
  api.patchFavorite.mockRejectedValue(new ApiError({ message: "Favorite not found.", status: 404 }));
  fireEvent.click(screen.getByText("Save"));
  await screen.findByText(/removed from Favorites, so the note can’t be saved/);
  const save = screen.getByRole("button", { name: "Save" });
  expect(save.getAttribute("aria-disabled")).toBe("true");
  fireEvent.click(save);
  fireEvent.keyDown(screen.getByRole("textbox"), { key: "Enter" });
  expect(screen.getByRole("textbox")).toHaveProperty("readOnly", false);
  expect(api.patchFavorite).toHaveBeenCalledOnce();
});

it("does not open a stale star read when a pending Favorites note settles first", async () => {
  showBothEditors();
  let saved!: () => void;
  let loaded!: () => void;
  api.patchFavorite.mockReturnValueOnce(new Promise(resolve => {
    saved = () => resolve({ favorite: { ...existing, note: "Original draft" } });
  }));
  api.listFavorites.mockReturnValueOnce(new Promise(resolve => { loaded = () => resolve([existing]); }));
  fireEvent.click(screen.getByText("Save"));
  await waitFor(() => expect(api.patchFavorite).toHaveBeenCalledOnce());
  fireEvent.click(screen.getByText("Reader"));
  editStar();
  await waitFor(() => expect(api.listFavorites).toHaveBeenCalledOnce());
  await act(async () => saved());
  await act(async () => loaded());
  expect(screen.queryByRole("textbox")).toBeNull();
  expect(mocks.toast).toHaveBeenCalledWith(expect.objectContaining({ title: "This note is being updated" }));
});

it("locks Favorites during a star write and keeps a late failure out of the next account", async () => {
  const rerender = showBothEditors();
  let fail!: () => void;
  api.patchFavorite.mockReturnValueOnce(new Promise((_, reject) => { fail = () => reject(new Error("offline")); }));
  fireEvent.click(screen.getByText("Reader"));
  editStar();
  fireEvent.change(await screen.findByDisplayValue("Original draft"), { target: { value: "Pending note" } });
  fireEvent.click(screen.getByText("Save"));
  fireEvent.click(screen.getByText("Favorites"));
  expect(screen.getByDisplayValue("Pending note")).toHaveProperty("readOnly", true);
  mocks.userId = "u2";
  rerender();
  await act(async () => fail());
  expect(screen.queryByRole("textbox")).toBeNull();
});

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
  await waitFor(() => expect(api.bulkUpdateFavoriteTags).toHaveBeenCalledWith(["f"], ["t"], "remove", expect.any(Function)));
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
  await waitFor(() => expect(api.patchFavorite).toHaveBeenCalledWith("f", { note: null, base_note: existing.note }));
  expect(api.bulkUpdateFavoriteTags).not.toHaveBeenCalled();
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
  expect(api.bulkUpdateFavoriteTags).not.toHaveBeenCalled();
  await act(async () => creation.finish("new"));
  expect(await screen.findByRole("button", { name: "Remove tag Review" })).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Remove tag Compare" })).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(api.bulkUpdateFavoriteTags.mock.calls).toEqual([
    [["f"], ["new"], "add", expect.any(Function)],
    [["f"], ["t"], "remove", expect.any(Function)],
  ]));
  expect(api.patchFavorite).toHaveBeenCalledExactlyOnceWith("f", { note: "Updated note", base_note: existing.note });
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
  await waitFor(() => expect(api.bulkUpdateFavoriteTags).toHaveBeenCalledExactlyOnceWith(["f"], ["new"], "add", expect.any(Function)));
});

it("can still save the note if tag creation fails", async () => {
  show();
  editStar();
  const creation = await startTag("Review");
  const note = screen.getByRole("textbox", { name: "Favorite note" });
  fireEvent.change(note, { target: { value: "Keep this draft" } });
  await act(async () => creation.fail());
  fireEvent.keyDown(note, { key: "Enter" });
  await waitFor(() => expect(api.patchFavorite).toHaveBeenCalledWith("f", { note: "Keep this draft", base_note: existing.note }));
  expect(api.bulkUpdateFavoriteTags).not.toHaveBeenCalled();
});

function changedNote(note: string | null) {
  return new ApiError({
    message: "The note was changed somewhere else.", status: 409, code: "note_conflict",
    bodyText: JSON.stringify({ favorite: { ...existing, note } }),
  });
}

it("shows the newer note when a save is refused and replaces it only on the next save", async () => {
  api.patchFavorite.mockRejectedValueOnce(changedNote("From the other tab"));
  show();
  editStar();
  const note = await screen.findByDisplayValue(existing.note!);
  fireEvent.change(note, { target: { value: "My text" } });
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  expect((await screen.findByRole("alert")).textContent).toContain("From the other tab");
  expect(note).toHaveProperty("value", "My text");
  expect(api.patchFavorite).toHaveBeenLastCalledWith("f", { note: "My text", base_note: existing.note });
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(screen.queryByLabelText("Favorite note")).toBeNull());
  expect(api.patchFavorite).toHaveBeenLastCalledWith("f", { note: "My text", base_note: "From the other tab" });
});

it("does not warn about this tab's own note after its answer was lost", async () => {
  api.patchFavorite.mockRejectedValueOnce(new Error("offline"));
  show();
  editStar();
  fireEvent.change(await screen.findByLabelText("Favorite note"), { target: { value: "First" } });
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.toast).toHaveBeenCalledOnce());
  fireEvent.keyDown(document, { key: "Escape" });
  // The first save did arrive.
  api.listFavorites.mockResolvedValue([{ ...existing, note: "First" }]);
  editStar();
  const note = await screen.findByDisplayValue("First");
  expect(screen.queryByRole("alert")).toBeNull();
  fireEvent.change(note, { target: { value: "First, then more" } });
  api.patchFavorite.mockRejectedValueOnce(changedNote("First"));
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(screen.queryByLabelText("Favorite note")).toBeNull());
  expect(api.patchFavorite).toHaveBeenLastCalledWith("f", { note: "First, then more", base_note: "First" });
});

it.each([
  ["the server refused that save", [new ApiError({ message: "Sign in again.", status: 401 })]],
  ["a newer note was shown since then", [new Error("offline"), changedNote("Theirs")]],
])("warns about a note equal to an earlier save when %s", async (_, failures) => {
  show();
  editStar();
  fireEvent.change(await screen.findByLabelText("Favorite note"), { target: { value: "First" } });
  for (const failure of failures) {
    api.patchFavorite.mockRejectedValueOnce(failure);
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Save" })).toHaveProperty("disabled", false));
  }
  const saves = api.patchFavorite.mock.calls.length;
  api.patchFavorite.mockRejectedValueOnce(changedNote("First"));
  fireEvent.change(screen.getByLabelText("Favorite note"), { target: { value: "Second" } });
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("First"));
  expect(api.patchFavorite).toHaveBeenCalledTimes(saves + 1);
});

it("warns when an unsaved Favorites draft started from an older note than the star just read", async () => {
  showBothEditors();
  fireEvent.click(screen.getByText("Reader"));
  api.listFavorites.mockResolvedValueOnce([{ ...existing, note: "Newer" }]);
  editStar();
  expect(await screen.findByDisplayValue("Original draft")).toBeTruthy();
  expect(screen.getByRole("alert").textContent).toContain("Newer");
  fireEvent.click(screen.getByText("Save"));
  await waitFor(() => expect(api.patchFavorite)
    .toHaveBeenCalledExactlyOnceWith("f", { note: "Original draft", base_note: "Newer" }));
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
  api.bulkUpdateFavoriteTags.mockRejectedValueOnce(new Error("offline"));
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
  expect(api.bulkUpdateFavoriteTags).toHaveBeenCalledTimes(2);
  expect(api.patchFavorite).toHaveBeenCalledExactlyOnceWith("f", { note: "Recheck at signing.", base_note: existing.note });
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
  const recheck = pauseStar(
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
  await recheck();
  expect(screen.getByDisplayValue("Check this clause.")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(api.patchFavorite).toHaveBeenCalledWith("f", { note: "Check this clause.", base_note: null }));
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

const other: favoritesApi.Favorite = { ...existing, id: "f2", item_uuid: "s2", note: "Second note", tags: [] };

/** Two stars that a new page takes away, with the real store of drafts. */
function showPage(stars: ReturnType<typeof favoritesApi.favoritesExists> = Promise.resolve({ s: "f", s2: "f2" })) {
  api.favoritesExists.mockReturnValue(stars);
  api.listFavorites.mockResolvedValue([existing, other]);
  const client = new QueryClient();
  let open = true;
  let mode: "visible" | "hidden" = "visible";
  const tree = () => (
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <Activity mode={mode}><FavoritesProvider>
          <p>Text</p>
          {open && <>
            <StarButton itemType="section" itemUuid="s" ariaLabel="First star" showTagSwatches={false} />
            <StarButton itemType="section" itemUuid="s2" ariaLabel="Second star" showTagSwatches={false} />
          </>}
        </FavoritesProvider></Activity>
      </MemoryRouter>
    </QueryClientProvider>
  );
  const view = render(tree());
  return {
    leave: () => { open = false; view.rerender(tree()); },
    back: () => { open = true; view.rerender(tree()); },
    check: () => { mode = "hidden"; view.rerender(tree()); },
    as: (id: string) => { mocks.userId = id; view.rerender(tree()); },
  };
}

async function openStar(name: "First star" | "Second star") {
  fireEvent.keyDown(screen.getByRole("button", { name }), { key: "ArrowDown" });
  return screen.findByRole<HTMLTextAreaElement>("textbox", { name: "Favorite note" });
}

const type = (note: HTMLElement, value: string) => fireEvent.change(note, { target: { value } });
const gone = () => waitFor(() => expect(screen.queryByRole("textbox")).toBeNull());
const UNSAVED = /unsaved changes/;

const closings: Record<string, (page: ReturnType<typeof showPage>) => Promise<void> | void> = {
  "Escape": () => { fireEvent.keyDown(document, { key: "Escape" }); },
  "a click outside": async () => {
    // The popover listens for outside presses from the next task on.
    await act(() => new Promise(resolve => setTimeout(resolve)));
    fireEvent.pointerDown(screen.getByText("Text"), { button: 0 });
    fireEvent.click(screen.getByText("Text"));
  },
  "leaving the page": page => { page.leave(); page.back(); },
};

it.each(Object.keys(closings))("shows a typed note again after %s, for its own item only", async how => {
  const page = showPage();
  type(await openStar("First star"), "Typed for the first");
  await closings[how](page);
  await gone();
  expect((await openStar("Second star")).value).toBe("Second note");
  expect(screen.queryByText(UNSAVED)).toBeNull();
  type(screen.getByRole("textbox"), "Typed for the second");
  await closings[how](page);
  await gone();
  expect(api.patchFavorite).not.toHaveBeenCalled();
  expect((await openStar("First star")).value).toBe("Typed for the first");
  expect(screen.getByText(UNSAVED)).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await gone();
  expect(api.patchFavorite).toHaveBeenCalledExactlyOnceWith("f", { note: "Typed for the first", base_note: existing.note });
  expect((await openStar("Second star")).value).toBe("Typed for the second");
});

it("discards a kept note on Cancel, on a return to the saved text and after a save", async () => {
  const page = showPage();
  type(await openStar("First star"), "Discard me");
  fireEvent.keyDown(document, { key: "Escape" });
  await gone();
  await openStar("First star");
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
  await gone();
  page.leave();
  page.back();
  type(await openStar("First star"), "Second thought");
  expect(screen.queryByText(UNSAVED)).toBeNull();
  fireEvent.keyDown(document, { key: "Escape" });
  await gone();
  type(await openStar("First star"), existing.note!);
  fireEvent.keyDown(document, { key: "Escape" });
  await gone();
  type(await openStar("First star"), "Saved");
  expect(screen.queryByText(UNSAVED)).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await gone();
  expect((await openStar("First star")).value).toBe(existing.note);
  expect(screen.queryByText(UNSAVED)).toBeNull();
});

it.each([["another account", "u2"], ["a sign-out", ""]])("clears a kept note on %s, also for a later return", async (_, id) => {
  const page = showPage();
  type(await openStar("First star"), "Private");
  fireEvent.keyDown(document, { key: "Escape" });
  await gone();
  type(await openStar("Second star"), "Still open");
  page.as(id);
  if (id) {
    expect((await openStar("First star")).value).toBe(existing.note);
    fireEvent.keyDown(document, { key: "Escape" });
    await gone();
  }
  page.as("u1");
  expect((await openStar("First star")).value).toBe(existing.note);
  fireEvent.keyDown(document, { key: "Escape" });
  await gone();
  expect((await openStar("Second star")).value).toBe("Second note");
});

it("saves the first text again when a save without an answer may have replaced it", async () => {
  showPage();
  api.patchFavorite.mockRejectedValueOnce(new Error("The answer was lost"));
  type(await openStar("First star"), "Unwanted");
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.toast).toHaveBeenCalledOnce());
  type(screen.getByRole("textbox"), existing.note!);
  // The earlier save stays in question after the editor closes.
  fireEvent.keyDown(document, { key: "Escape" });
  await gone();
  expect((await openStar("First star")).value).toBe(existing.note);
  api.patchFavorite.mockRejectedValueOnce(changedNote("Unwanted"));
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await gone();
  expect(api.patchFavorite.mock.calls.slice(1)).toEqual([
    ["f", { note: existing.note, base_note: existing.note }],
    ["f", { note: existing.note, base_note: "Unwanted" }],
  ]);
});

it("discards a kept note when the star is removed", async () => {
  showPage();
  api.deleteFavorite.mockResolvedValue(undefined);
  type(await openStar("First star"), "Old draft");
  fireEvent.keyDown(document, { key: "Escape" });
  await gone();
  await openStar("First star");
  fireEvent.click(screen.getByRole("button", { name: "Remove favorite" }));
  fireEvent.click(screen.getByRole("button", { name: "Remove from favorites" }));
  await screen.findByRole("button", { name: "First star", pressed: false });
  await gone();
  // The server can give the item its old id again.
  expect((await openStar("First star")).value).toBe(existing.note);
  expect(screen.queryByText(UNSAVED)).toBeNull();
});

it("shows a newer note from another tab before a kept note can replace it", async () => {
  showPage();
  type(await openStar("First star"), "Mine");
  fireEvent.keyDown(document, { key: "Escape" });
  await gone();
  api.listFavorites.mockResolvedValue([{ ...existing, note: "From the other tab" }, other]);
  expect((await openStar("First star")).value).toBe("Mine");
  expect(screen.getByRole("alert").textContent).toContain("From the other tab");
  type(screen.getByRole("textbox"), "Mine, longer");
  fireEvent.keyDown(document, { key: "Escape" });
  await gone();
  expect((await openStar("First star")).value).toBe("Mine, longer");
  expect(screen.getByRole("alert").textContent).toContain("From the other tab");
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(api.patchFavorite)
    .toHaveBeenCalledExactlyOnceWith("f", { note: "Mine, longer", base_note: "From the other tab" }));
});

it("says once that a save failed after the person left, and keeps the text", async () => {
  let fail!: () => void;
  api.patchFavorite.mockReturnValueOnce(new Promise((_, reject) => { fail = () => reject(new Error("offline")); }));
  const page = showPage();
  type(await openStar("First star"), "Slow note");
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  page.leave();
  await act(async () => fail());
  expect(mocks.toast).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ title: "Couldn’t save your note" }));
  page.back();
  expect((await openStar("First star")).value).toBe("Slow note");
});

it("says nothing about a late failure to the next account", async () => {
  let fail!: () => void;
  api.patchFavorite.mockReturnValueOnce(new Promise((_, reject) => { fail = () => reject(new Error("offline")); }));
  const page = showPage();
  type(await openStar("First star"), "Private");
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  page.as("u2");
  await act(async () => fail());
  expect(mocks.toast).not.toHaveBeenCalled();
  expect((await openStar("First star")).value).toBe(existing.note);
});

it("does not bring a note back when Cancel moves a new star to the heading", async () => {
  api.favoritesExists.mockResolvedValue({});
  api.listFavorites.mockResolvedValue([]);
  api.upsertFavorite.mockImplementation(async () => {
    const favorite = { ...existing, note: null, tags: [] };
    api.listFavorites.mockResolvedValue([favorite]);
    return { favorite, created: true };
  });
  show(
    <div data-section-heading="">
      <SectionActions agreementUuid="a" sectionUuid="s" title="Terms" getText={() => ""} starContext={{}} isMobile={false} />
    </div>,
  );
  fireEvent.focusIn(screen.getByRole("button", { name: "Copy link to Terms" }));
  await act(async () => editStar());
  type(await screen.findByRole("textbox"), "Canceled");
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
  await gone();
  await act(async () => editStar());
  expect(await screen.findByRole("textbox")).toHaveProperty("value", "");
  type(screen.getByRole("textbox"), "Kept");
  fireEvent.keyDown(document, { key: "Escape" });
  await gone();
  await act(async () => editStar());
  expect(await screen.findByDisplayValue("Kept")).toBeTruthy();
});

it("does not add an item back that another tab removed", async () => {
  showPage();
  const star = await screen.findByRole("button", { name: "First star", pressed: true });
  api.listFavorites.mockResolvedValue([other]);
  fireEvent.click(star);
  await screen.findByRole("button", { name: "First star", pressed: false });
  expect(api.upsertFavorite).not.toHaveBeenCalled();
  expect(screen.queryByRole("dialog")).toBeNull();
  expect(mocks.toast).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ title: "This item was removed from Favorites" }));
});

const REMOVED = /removed from Favorites, so the note can’t be saved/;

it("gives the text back when another tab removed the item before the save", async () => {
  showPage();
  const note = await openStar("First star");
  api.patchFavorite.mockRejectedValue(new ApiError({ message: "Favorite not found.", status: 404 }));
  type(note, "Copy me");
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  expect((await screen.findByRole("alert")).textContent).toMatch(REMOVED);
  // The editor says it. A second message would cover the text.
  expect(mocks.toast).not.toHaveBeenCalled();
  expect(note.value).toBe("Copy me");
  expect(note.readOnly).toBe(false);
  expect(screen.getByRole("button", { name: "Save" })).toHaveProperty("disabled", true);
  api.listFavorites.mockResolvedValue([other]);
  fireEvent.keyDown(document, { key: "Escape" });
  await gone();
  expect((await openStar("First star")).value).toBe("Copy me");
  expect(screen.getByRole("alert").textContent).toMatch(REMOVED);
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
  await screen.findByRole("button", { name: "First star", pressed: false });
  expect(api.upsertFavorite).not.toHaveBeenCalled();
});

it("moves a kept note to the item that another tab removed and added again", async () => {
  showPage();
  type(await openStar("First star"), "Mine");
  fireEvent.keyDown(document, { key: "Escape" });
  await gone();
  api.listFavorites.mockResolvedValue([{ ...existing, id: "f3", note: "New one" }, other]);
  expect((await openStar("First star")).value).toBe("Mine");
  expect(screen.getByRole("alert").textContent).toContain("New one");
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(api.patchFavorite)
    .toHaveBeenCalledExactlyOnceWith("f3", { note: "Mine", base_note: "New one" }));
});

const projects = ["p", "q", "r"].map((id, sort_order) => ({
  id, name: `Project ${id}`, color: "blue" as const, is_default: id === "p", sort_order, created_at: null,
}));

async function chooseProject(name: string) {
  HTMLElement.prototype.scrollIntoView ??= () => {};
  HTMLElement.prototype.hasPointerCapture ??= () => false;
  const field = screen.getByRole("combobox", { name: "Favorite project" });
  await waitFor(() => expect(field).toHaveProperty("disabled", false));
  fireEvent.keyDown(field, { key: "Enter" });
  fireEvent.keyDown(await screen.findByRole("option", { name }), { key: "Enter" });
}

it("moves the item out of the project that a new choice replaces, and keeps its others", async () => {
  api.listFavoriteProjects.mockResolvedValue(projects);
  // Another tab added project r while this editor was open.
  const moved = { ...existing, project_id: "q", project_ids: ["r", "p", "q"] };
  api.patchFavorite.mockResolvedValue({ favorite: moved });
  vi.mocked(setFavoriteProjects).mockRejectedValueOnce(new Error("offline")).mockResolvedValue(undefined);
  showPage();
  await openStar("First star");
  await chooseProject("Project q");
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.toast).toHaveBeenCalledWith(expect.objectContaining({
    title: "Couldn't save", description: "The item is now in both projects. Save again to finish the move.",
  })));
  // A second try finishes the move.
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await gone();
  expect(api.patchFavorite.mock.calls).toEqual([["f", { project_id: "q" }], ["f", { project_id: "q" }]]);
  expect(vi.mocked(setFavoriteProjects).mock.calls).toEqual([["f", ["r", "q"]], ["f", ["r", "q"]]]);
});

it.each([true, false])("reports a late failure to move the project to its own account only (same account: %s)", async same => {
  let fail!: () => void;
  api.listFavoriteProjects.mockResolvedValue(projects);
  api.patchFavorite.mockReturnValueOnce(new Promise((_, reject) => { fail = () => reject(new Error("offline")); }));
  const page = showPage();
  await openStar("First star");
  await chooseProject("Project q");
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(api.patchFavorite).toHaveBeenCalledOnce());
  if (same) page.leave();
  else page.as("u2");
  await act(async () => fail());
  expect(mocks.toast.mock.calls.map(([{ title }]) => title)).toEqual(same ? ["Couldn't save your changes to a favorite"] : []);
});

it("saves a pressed star after the person leaves during a slow lookup", async () => {
  let finish!: (rows: favoritesApi.Favorite[]) => void;
  const page = showPage();
  page.leave();
  api.favoritesExists.mockReturnValue(new Promise(() => {}));
  mocks.userId = "u3";
  page.as("u3");
  page.back();
  api.listFavorites.mockReturnValueOnce(new Promise(resolve => { finish = resolve; }));
  api.upsertFavorite.mockResolvedValue({ favorite: existing, created: true });
  fireEvent.click(screen.getByRole("button", { name: "First star" }));
  await waitFor(() => expect(api.listFavorites).toHaveBeenCalledOnce());
  page.leave();
  await act(async () => finish([]));
  await waitFor(() => expect(api.upsertFavorite).toHaveBeenCalledOnce());
});

it("saves a star that was pressed just before the person left", async () => {
  api.favoritesExists.mockResolvedValue({});
  api.upsertFavorite.mockResolvedValue({ favorite: existing, created: true });
  const page = showPage();
  api.favoritesExists.mockResolvedValue({});
  page.leave();
  page.as("u6");
  page.back();
  await act(async () => {});
  fireEvent.click(screen.getByRole("button", { name: "First star" }));
  page.leave();
  await waitFor(() => expect(api.upsertFavorite).toHaveBeenCalledOnce());
  // A press before a session check or for another account waits for a new press.
  page.back();
  fireEvent.click(screen.getByRole("button", { name: "Second star" }));
  page.as("u7");
  await act(() => new Promise(resolve => setTimeout(resolve, DOUBLE_CLICK_MS + 50)));
  expect(api.upsertFavorite).toHaveBeenCalledOnce();
});

it("does not save a pressed star while nobody knows who is signed in", async () => {
  let finish!: (rows: favoritesApi.Favorite[]) => void;
  api.favoritesExists.mockReturnValue(new Promise(() => {}));
  const page = showPage(new Promise(() => {}));
  api.listFavorites.mockReturnValueOnce(new Promise(resolve => { finish = resolve; }));
  fireEvent.click(screen.getByRole("button", { name: "First star" }));
  await waitFor(() => expect(api.listFavorites).toHaveBeenCalledOnce());
  page.leave();
  page.check();
  await act(async () => finish([]));
  expect(api.upsertFavorite).not.toHaveBeenCalled();
});

it("does not save a pressed star for the next account", async () => {
  let finish!: (rows: favoritesApi.Favorite[]) => void;
  api.favoritesExists.mockReturnValue(new Promise(() => {}));
  const page = showPage();
  api.favoritesExists.mockReturnValue(new Promise(() => {}));
  page.as("u4");
  api.listFavorites.mockReturnValueOnce(new Promise(resolve => { finish = resolve; }));
  fireEvent.click(screen.getByRole("button", { name: "First star" }));
  await waitFor(() => expect(api.listFavorites).toHaveBeenCalledOnce());
  page.as("u5");
  await act(async () => finish([]));
  expect(api.upsertFavorite).not.toHaveBeenCalled();
  expect(mocks.toast).not.toHaveBeenCalled();
});

it("gives an anonymous visitor one message with a way to sign in and come back", async () => {
  mocks.userId = "";
  const { toast } = await vi.importActual<typeof import("@/hooks/use-toast")>("@/hooks/use-toast");
  mocks.toast.mockImplementationOnce(toast).mockImplementationOnce(toast);
  render(<Toaster />);
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={["/search?year=2024&q=a+b#top"]}>
        <FavoritesProvider><StarButton itemType="section" itemUuid="s" /></FavoritesProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
  const star = screen.getByRole("button", { name: /^Add to favorites/ });
  fireEvent.click(star);
  fireEvent.click(star);

  const link = screen.getByRole("link", { name: "Sign in" });
  expect(link.getAttribute("href")).toBe(`/login?next=${encodeURIComponent("/search?year=2024&q=a+b#top")}`);
  expect(screen.getAllByText("Sign in to favorite")).toHaveLength(1);
});
