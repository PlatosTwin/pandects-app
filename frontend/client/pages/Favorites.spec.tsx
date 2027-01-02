// @vitest-environment jsdom
import { Activity, createElement } from "react";
import { onlineManager, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes, useNavigate } from "react-router-dom";
import { afterEach, beforeAll, beforeEach, describe, expect, it, onTestFinished, vi } from "vitest";

import type { Favorite } from "@/lib/favorites-api";

const mocks = vi.hoisted(() => ({ toast: vi.fn(), userId: "u1" }));

vi.mock("@/hooks/use-auth", () => ({
  useAuth: () => ({ status: "authenticated", user: { id: mocks.userId, email: "a@example.com" } }),
}));
vi.mock("@/hooks/use-toast", () => ({
  useToast: () => ({ toast: mocks.toast }),
  toast: (message: unknown) => {
    mocks.toast(message);
    return { dismiss: vi.fn() };
  },
}));
vi.mock("@/lib/favorites-api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/favorites-api")>()),
  listFavorites: vi.fn(),
  createProject: vi.fn(),
  patchProject: vi.fn(),
  createTag: vi.fn(),
  bulkMoveFavorites: vi.fn(),
  bulkCopyFavorites: vi.fn(),
  bulkUpdateFavoriteTags: vi.fn(),
  patchFavorite: vi.fn(),
  patchTag: vi.fn(),
  deleteFavorite: vi.fn(),
  deleteProject: vi.fn(),
  deleteTag: vi.fn(),
  favoritesExists: vi.fn(),
  getFavoriteTags: vi.fn(async () => []),
  listTags: vi.fn(async () => []),
  listFavoriteProjects: vi.fn(async () => []),
}));
vi.mock("@/components/favorites/api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/components/favorites/api")>()),
  FAVORITES_BATCH_LIMIT: 2, // Exercise the boundary without rendering 501 rows.
  fetchAgreementMetadataBatch: vi.fn(async () => ({})),
  fetchSectionDetailsBatch: vi.fn(async () => ({})),
}));

import { ApiError } from "@/lib/api/client";
import * as favoritesApi from "@/lib/favorites-api";
import { fetchAgreementMetadataBatch, fetchSectionDetailsBatch } from "@/components/favorites/api";
import { StarButton } from "@/components/StarButton";
import { ReaderBackLink } from "@/components/reader/ReaderBackLink";
import { parseAgreementOrigin } from "@/lib/agreement-links";
import { FavoritesProvider } from "@/contexts/FavoritesContext";
import FavoritesPage from "./Favorites";

const api = vi.mocked(favoritesApi);

async function delayReconnect(rows: Favorite[]) {
  let finish!: () => void;
  api.listFavorites.mockImplementationOnce(() => new Promise(resolve => { finish = () => resolve(rows); }));
  onlineManager.setOnline(false);
  onlineManager.setOnline(true);
  await waitFor(() => expect(api.listFavorites).toHaveBeenCalledTimes(2));
  return () => act(async () => finish());
}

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

function mountPage(withStar = false, client = new QueryClient()) {
  render(
    createElement(
      QueryClientProvider,
      { client },
      createElement(
        MemoryRouter,
        null,
        createElement(
          FavoritesProvider,
          null,
          createElement(FavoritesPage),
          withStar && createElement(StarButton, { itemType: "section", itemUuid: "s1" }),
        ),
      ),
    ),
  );
  return client;
}

async function renderPage(withStar = false) {
  const client = mountPage(withStar);
  await waitFor(() => expect(screen.queryByLabelText("Loading favorites")).toBeNull());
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
  mocks.userId = "u1";
  api.listFavorites.mockReset();
  api.createProject.mockReset();
  api.patchProject.mockReset();
  api.createTag.mockReset();
  api.patchTag.mockReset();
  api.bulkMoveFavorites.mockReset();
  api.bulkCopyFavorites.mockReset();
  api.bulkUpdateFavoriteTags.mockReset();
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView");
  mocks.toast.mockReset();
});

describe("Favorites page", () => {
  it.each([
    { field: "New project name", limit: 120, open: [], write: api.createProject },
    { field: "Project name for Work", limit: 120, open: ["Edit project Work"], write: api.patchProject },
    { field: "New tag name", limit: 64, open: [/^Add tags/], write: api.createTag },
    { field: "New bulk tag name", limit: 64, open: ["Apply/remove tags"], write: api.createTag },
    { field: "Tag name for Review", limit: 64, open: ["Open tag manager", "Edit tag Review"], write: api.patchTag },
  ])("lets the IME confirm text in $field before Enter saves", async ({ field, limit, open, write }) => {
    const project = { id: "p1", name: "Work", color: "blue", sort_order: 0, is_default: true, created_at: null } as const;
    const tag = { id: "t", name: "Review", color: "blue", created_at: null } as const;
    const newTag = { ...tag, id: "t2", name: "日本" };
    api.listFavorites.mockResolvedValue([fav({})]);
    api.listFavoriteProjects.mockResolvedValueOnce([project]);
    api.listTags.mockResolvedValueOnce([tag]);
    api.createProject.mockResolvedValue({ ...project, id: "p2", name: "日本", is_default: false });
    api.patchProject.mockResolvedValue({ ...project, name: "日本" });
    api.createTag.mockResolvedValue({ tag: newTag, created: true });
    api.patchTag.mockResolvedValue({ ...tag, name: "日本" });
    api.bulkUpdateFavoriteTags.mockResolvedValue({
      action: "add", tag_ids: ["t2"], favorite_ids: ["f"], updated: 1, tags_by_favorite: { f: [newTag] },
    });
    await renderPage();
    if (field === "New bulk tag name") fireEvent.click(screen.getByLabelText("Select all visible favorites"));
    for (const name of open) fireEvent.click(await screen.findByRole("button", { name }));
    const input = await screen.findByLabelText<HTMLInputElement>(field);
    // The API refuses a longer name.
    expect(input.maxLength).toBe(limit);
    fireEvent.compositionStart(input);
    fireEvent.change(input, { target: { value: "にほん" } });
    expect(fireEvent.keyDown(input, { key: "Enter", isComposing: true })).toBe(true);
    fireEvent.compositionEnd(input);
    fireEvent.change(input, { target: { value: "日本" } });
    expect(fireEvent.keyDown(input, { key: "Enter", keyCode: 229 })).toBe(true);
    expect(write).not.toHaveBeenCalled();
    fireEvent.keyDown(input, { key: "Enter" });
    await waitFor(() => expect(write).toHaveBeenCalledOnce());
    expect(write.mock.calls[0].at(-1)).toMatchObject({ name: "日本" });
  });

  it.each([
    { kind: "project", open: ["Edit project Work"], write: api.patchProject, id: "p1", picker: 0 },
    { kind: "tag", open: ["Open tag manager", "Edit tag Work"], write: api.patchTag, id: "t", picker: -1 },
  ])("sends only the changed $kind field, so an older tab cannot undo a rename", async ({ open, write, id, picker }) => {
    const label = { name: "Work", color: "blue", created_at: null } as const;
    const project = { ...label, id: "p1", sort_order: 0, is_default: true };
    api.listFavorites.mockResolvedValue([fav({})]);
    api.listFavoriteProjects.mockResolvedValueOnce([project]);
    api.listTags.mockResolvedValueOnce([{ ...label, id: "t" }]);
    api.patchProject.mockResolvedValue({ ...project, name: "Renamed", color: "teal" });
    api.patchTag.mockResolvedValue({ ...label, id: "t", name: "Renamed", color: "teal" });
    await renderPage();
    for (const name of open) fireEvent.click(await screen.findByRole("button", { name }));
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(write).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: open.at(-1) }));
    fireEvent.click(screen.getAllByRole("button", { name: "Use teal color" }).at(picker)!);
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(write).toHaveBeenCalledExactlyOnceWith(id, { color: "teal" }));
  });

  it.each([
    { title: "Couldn't create project", open: [], field: "New project name", write: api.createProject },
    { title: "Couldn't update project", open: ["Edit project Work"], field: "Project name for Work", write: api.patchProject },
    { title: "Couldn't create tag", open: [/^Add tags/], field: "New tag name", write: api.createTag },
    { title: "Couldn't create tag", open: ["Apply/remove tags"], field: "New bulk tag name", write: api.createTag },
    { title: "Couldn't update tag", open: ["Open tag manager", "Edit tag Review"], field: "Tag name for Review", write: api.patchTag },
    { title: "Couldn't delete project", open: ["Delete project Work", "Delete project"], write: api.deleteProject },
    { title: "Couldn't delete tag", open: ["Open tag manager", "Delete tag Review", "Delete tag"], write: api.deleteTag },
    { title: "Couldn't delete tag", open: [/^Add tags/, "Delete tag Review", "Delete tag"], write: api.deleteTag },
    { title: "Couldn't remove favorite", open: [/^Remove favorite/, "Remove from favorites"], write: api.deleteFavorite },
  ])("gives the server's reason: $title ($open)", async ({ title, open, field, write }) => {
    const project = { id: "p1", name: "Work", color: "blue", sort_order: 0, is_default: true, created_at: null } as const;
    api.listFavorites.mockResolvedValue([fav({})]);
    api.listFavoriteProjects.mockResolvedValueOnce([project, { ...project, id: "p2", name: "Other" }]);
    api.listTags.mockResolvedValueOnce([{ id: "t", name: "Review", color: "blue" }]);
    const reason = "A project with that name already exists.";
    write.mockRejectedValueOnce(new ApiError({ status: 409, message: reason }));
    await renderPage();
    if (field === "New bulk tag name") fireEvent.click(screen.getByLabelText("Select all visible favorites"));
    for (const name of open) fireEvent.click(await screen.findByRole("button", { name }));
    if (field) {
      const input = screen.getByLabelText(field);
      fireEvent.change(input, { target: { value: "Taken" } });
      fireEvent.keyDown(input, { key: "Enter" });
    }
    await waitFor(() => expect(mocks.toast).toHaveBeenCalledWith({ title, description: reason, variant: "destructive" }));
  });

  it.each([
    { action: "Create", field: "New project name", open: [], write: api.createProject },
    { action: "Save", field: "Project name for Work", open: ["Edit project Work"], write: api.patchProject },
    { action: "Create", field: "New tag name", open: [/^Add tags/], write: api.createTag },
    { action: "Create", field: "New bulk tag name", open: ["Apply/remove tags"], write: api.createTag },
    { action: "Save", field: "Tag name for Review", open: ["Open tag manager", "Edit tag Review"], write: api.patchTag },
    { action: "Apply", open: ["Apply/remove tags", "Review"], write: api.bulkUpdateFavoriteTags },
    { action: "Remove", open: ["Apply/remove tags", "Review"], write: api.bulkUpdateFavoriteTags },
    { action: "Delete tag", open: ["Open tag manager", "Delete tag Review"], write: api.deleteTag },
    { action: "Remove from favorites", open: [/^Remove favorite/], write: api.deleteFavorite },
    { action: "Save", field: /^Note for/, open: [/^Add a note/], write: api.patchFavorite },
  ])("keeps focus on $action while it runs and sends it once ($field$open)", async ({ action, field, open, write }) => {
    const project = { id: "p1", name: "Work", color: "blue", sort_order: 0, is_default: true, created_at: null } as const;
    api.listFavorites.mockResolvedValue([fav({})]);
    api.listFavoriteProjects.mockResolvedValueOnce([project]);
    api.listTags.mockResolvedValueOnce([{ id: "t", name: "Review", color: "blue" }]);
    write.mockReset().mockReturnValueOnce(new Promise<never>(() => {}));
    await renderPage();
    if (open[0] === "Apply/remove tags") fireEvent.click(screen.getByLabelText("Select all visible favorites"));
    for (const name of open) fireEvent.click(await screen.findByRole("button", { name }));
    if (field) fireEvent.change(await screen.findByRole("textbox", { name: field }), { target: { value: "New" } });
    const button = screen.getAllByRole("button", { name: action }).at(-1)!;
    button.focus();
    fireEvent.click(button);
    await waitFor(() => expect(write).toHaveBeenCalledOnce());
    expect(button).toHaveProperty("disabled", false);
    expect(button.getAttribute("aria-disabled")).toBe("true");
    expect(document.activeElement).toBe(button);
    fireEvent.click(button);
    expect(write).toHaveBeenCalledOnce();
  });

  it.each([
    { after: "saving a note", open: [/^Add a note/], field: /^Note for/, press: "Save", target: /^Edit note/ },
    { after: "canceling a note", open: [/^Add a note/], field: /^Note for/, press: "Cancel", target: /^Add a note/ },
    { after: "renaming a project", open: ["Edit project Work"], field: "Project name for Work", press: "Save", target: "Edit project Work" },
    { after: "renaming a tag", open: ["Open tag manager", "Edit tag Review"], field: "Tag name for Review", press: "Save", target: "Edit tag Review" },
    { after: "deleting a tag", open: ["Open tag manager", "Delete tag Review"], press: "Delete tag", target: /tag manager$/ },
    { after: "deleting a tag in the editor", open: [/^Add tags/, "Delete tag Review"], press: "Delete tag", target: /^Add tags/ },
    { after: "deleting a project", open: ["Delete project Work"], press: "Delete project", target: /^All projects/ },
  ])("returns focus to a sensible control after $after", async ({ open, field, press, target }) => {
    const project = { id: "p1", name: "Work", color: "blue", sort_order: 0, is_default: true, created_at: null } as const;
    const tag = { id: "t", name: "Review", color: "blue", created_at: null } as const;
    api.listFavorites.mockResolvedValue([fav({})]);
    api.listFavoriteProjects.mockResolvedValueOnce([project, { ...project, id: "p2", name: "Other" }]);
    api.listTags.mockResolvedValueOnce([tag]);
    api.patchFavorite.mockReset().mockResolvedValue({ favorite: fav({ note: "Work" }) });
    api.patchProject.mockResolvedValue(project);
    api.patchTag.mockResolvedValue(tag);
    api.deleteTag.mockReset().mockResolvedValue(undefined);
    api.deleteProject.mockReset().mockResolvedValue({ deleted: true, reassigned_to_project_id: "p2", moved: 0 });
    await renderPage();
    for (const name of open) {
      const button = await screen.findByRole("button", { name });
      button.focus();
      fireEvent.click(button);
    }
    if (field) fireEvent.change(await screen.findByRole("textbox", { name: field }), { target: { value: "Changed" } });
    const button = screen.getAllByRole("button", { name: press }).at(-1)!;
    button.focus();
    fireEvent.click(button);
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("button", { name: target })));
  });

  it("moves focus to a neighbor after removing a row, and to the page after the last one", async () => {
    api.listFavorites.mockResolvedValue(["a", "b", "c"].map(id => fav({ id, item_uuid: id })));
    api.deleteFavorite.mockReset().mockResolvedValue(undefined);
    const main = document.createElement("main");
    main.tabIndex = -1;
    document.body.append(main);
    await renderPage();
    const remove = async (index: number) => {
      const button = screen.getAllByRole("button", { name: /^Remove favorite/ })[index];
      button.focus();
      fireEvent.click(button);
      const confirm = await screen.findByRole("button", { name: "Remove from favorites" });
      confirm.focus();
      fireEvent.click(confirm);
    };
    const [, second, third] = screen.getAllByRole("button", { name: /^Remove favorite/ });
    await remove(0);
    await waitFor(() => expect(document.activeElement).toBe(second));
    await remove(1);
    await waitFor(() => expect(document.activeElement).toBe(second));
    expect(third.isConnected).toBe(false);
    await remove(0);
    await waitFor(() => expect(document.activeElement).toBe(main));
    main.remove();
  });

  it("returns to the same project, type, filters and row after opening an agreement", async () => {
    const a = { agreement_uuid: "a", year: 2021, acquirer: "Buyer", target: "Acme", transaction_price_total: null };
    vi.mocked(fetchAgreementMetadataBatch).mockResolvedValueOnce({ a });
    api.listFavorites.mockResolvedValue([
      fav({ id: "1", agreement_uuid: "a", project_id: "p2" }),
      fav({ id: "2", agreement_uuid: "a", project_id: "p2", item_type: "agreement" }),
      fav({ id: "3", agreement_uuid: "a", project_id: "p1" }),
    ]);
    api.listFavoriteProjects.mockResolvedValueOnce(["Personal", "Work"].map((name, i) => ({
      id: `p${i + 1}`, name, color: "blue", sort_order: i, is_default: !i, created_at: null,
    })));
    const scrollBy = vi.spyOn(window, "scrollBy").mockImplementation(() => {});
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter initialEntries={["/favorites"]}>
          <FavoritesProvider>
            <Routes>
              <Route path="/favorites" element={<FavoritesPage />} />
              <Route path="/agreements/:id" element={<ReaderBackLink origin={parseAgreementOrigin("/favorites")} compact={false} />} />
            </Routes>
          </FavoritesProvider>
        </MemoryRouter>
      </QueryClientProvider>,
    );
    await screen.findByText("3 of 3 shown");
    fireEvent.click(await screen.findByText("Work"));
    fireEvent.mouseDown(screen.getByRole("tab", { name: "Sections (2)" }), { button: 0 });
    fireEvent.click(screen.getByLabelText("Open filters"));
    fireEvent.change(screen.getByLabelText("Target filter"), { target: { value: "Acme" } });
    fireEvent.keyDown(screen.getByLabelText("Target filter"), { key: "Escape" });
    await screen.findByText("1 of 3 shown");
    const link = screen.getByRole("link", { name: /^Open / });
    vi.spyOn(link, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 200, 80, 30));
    fireEvent.click(link);
    fireEvent.click(await screen.findByRole("link", { name: "Back to Favorites" }));
    await screen.findByText("1 of 3 shown");
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("link", { name: /^Open / })));
    expect(scrollBy).toHaveBeenCalledWith(expect.objectContaining({ top: -200 }));
    fireEvent.click(screen.getByLabelText("Open filters"));
    expect(screen.getByLabelText("Target filter")).toHaveProperty("value", "Acme");
  });

  it("keeps the type and row for the reader's Back link after browser Back and Forward", async () => {
    api.listFavorites.mockResolvedValue([
      fav({ id: "1", agreement_uuid: "a" }), fav({ id: "2", agreement_uuid: "a", item_type: "agreement" }),
    ]);
    vi.spyOn(window, "scrollBy").mockImplementation(() => {});
    function Step({ to }: { to: number }) {
      const navigate = useNavigate();
      return <button onClick={() => navigate(to)}>{to < 0 ? "Browser back" : "Browser forward"}</button>;
    }
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter initialEntries={["/favorites"]}>
          <FavoritesProvider>
            <Step to={-1} />
            <Step to={1} />
            <Routes>
              <Route path="/favorites" element={<FavoritesPage />} />
              <Route path="/agreements/:id" element={<ReaderBackLink origin={parseAgreementOrigin("/favorites")} compact={false} />} />
            </Routes>
          </FavoritesProvider>
        </MemoryRouter>
      </QueryClientProvider>,
    );
    const onOneDeal = async () => {
      await screen.findByText("1 of 2 shown");
      await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("link", { name: /^Open/ })));
    };
    await screen.findByText("2 of 2 shown");
    fireEvent.mouseDown(screen.getByRole("tab", { name: "Deals (1)" }), { button: 0 });
    fireEvent.click(await screen.findByRole("link", { name: /^Open/ }));
    fireEvent.click(screen.getByText("Browser back"));
    await onOneDeal();
    fireEvent.click(screen.getByText("Browser forward"));
    fireEvent.click(await screen.findByRole("link", { name: "Back to Favorites" }));
    await onOneDeal();
  });

  it("retries projects and tags separately without losing the selection or claiming the lists are empty", async () => {
    const work = { id: "p1", name: "Work", color: "blue", sort_order: 0, is_default: true, created_at: null } as const;
    api.listFavorites.mockResolvedValue([fav({})]);
    api.listFavoriteProjects.mockClear().mockRejectedValueOnce(new Error("down")).mockResolvedValueOnce([work]);
    api.listTags.mockClear().mockRejectedValueOnce(new Error("down"))
      .mockResolvedValueOnce([{ id: "t1", name: "Review", color: "amber" }]);
    const client = mountPage(false, new QueryClient({ defaultOptions: { queries: { retry: false } } }));
    await screen.findByText("1 of 1 shown");
    fireEvent.click(screen.getByLabelText("Select all visible favorites"));
    expect(screen.getByLabelText("Move selected favorites to project")).toHaveProperty("disabled", true);
    fireEvent.click(await screen.findByRole("button", { name: "Retry projects" }));
    await waitFor(() => expect(screen.getByLabelText("Move selected favorites to project")).toHaveProperty("disabled", false));
    expect(api.listTags).toHaveBeenCalledOnce();
    fireEvent.click(screen.getByLabelText("Open tag manager"));
    expect(screen.queryByText("No tags yet.")).toBeNull();
    fireEvent.click(await screen.findByRole("button", { name: "Retry tags" }));
    await screen.findByLabelText("Edit tag Review");
    expect(api.listFavoriteProjects).toHaveBeenCalledTimes(2);
    expect(api.listFavorites).toHaveBeenCalledOnce();
    expect(screen.getByText("1 selected")).toBeTruthy();

    api.listTags.mockRejectedValueOnce(new Error("down"));
    await act(async () => { await client.invalidateQueries({ queryKey: ["favorites", "tags", "u1"] }); });
    expect(await screen.findByText("Couldn’t refresh tags.")).toBeTruthy();
    expect(screen.getByLabelText("Edit tag Review")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Retry tags" }));
    expect(await screen.findByText("No tags yet.")).toBeTruthy();
  });

  it("counts a favorite in two projects only once in All projects", async () => {
    api.listFavorites.mockResolvedValue([fav({ project_ids: ["p1", "p2"] })]);
    api.listFavoriteProjects.mockResolvedValueOnce(["p1", "p2"].map((id, i) => ({
      id, name: i ? "Work" : "Personal", color: "blue", sort_order: i, is_default: !i, created_at: null,
    })));
    await renderPage();
    const expand = screen.queryByRole("button", { name: "Expand projects" });
    if (expand) fireEvent.click(expand);
    for (const name of ["All projects", "Work", "Personal"]) {
      const button = (await screen.findByText(name)).closest("button");
      expect(button?.textContent).toBe(`${name}1`);
      // A long name is cut after three lines. The title shows the rest.
      if (name !== "All projects") expect(screen.getByTitle(name)).toBeTruthy();
    }
  });

  it.each([
    ["Personal", "p1", false],
    ["Work", "p2", false],
    ["Archive", "p3", true],
  ] as const)("moves a copied favorite only when dropped on a new project (%s)", async (name, projectId, move) => {
    api.listFavorites.mockResolvedValue([fav({ project_ids: ["p1", "p2"] })]);
    api.listFavoriteProjects.mockResolvedValueOnce(["Personal", "Work", "Archive"].map((name, i) => ({
      id: `p${i + 1}`, name, color: "blue", sort_order: i, is_default: !i, created_at: null,
    })));
    api.bulkMoveFavorites.mockResolvedValue({ favorite_ids: ["f"], project_id: projectId, moved: 1 });
    const client = await renderPage();
    const expand = screen.queryByRole("button", { name: "Expand projects" });
    if (expand) fireEvent.click(expand);
    fireEvent.click(await screen.findByText("Work"));
    const handle = screen.getByTitle("Drag to project");
    const target = screen.getByText(name).closest("button");
    // jsdom has no layout. Give the real drag sensor a row, a drop target under the
    // pointer, and a taller project below it that the dragged row covers more.
    const taller = screen.getByText(name === "Archive" ? "Personal" : "Archive").closest("button");
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      if (this === target) return new DOMRect(100, 100, 120, 40);
      if (this === taller) return new DOMRect(100, 140, 120, 80);
      return this.contains(handle) ? new DOMRect(300, 100, 120, 160) : new DOMRect();
    });
    document.elementsFromPoint = () => [handle, target!.firstElementChild!, target!, document.body];
    onTestFinished(() => { Reflect.deleteProperty(document, "elementsFromPoint"); });
    fireEvent.pointerDown(handle, { isPrimary: true, button: 0, clientX: 310, clientY: 110 });
    fireEvent.pointerMove(document, { clientX: 295, clientY: 110 });
    fireEvent.pointerMove(document, { clientX: 110, clientY: 110 });
    fireEvent.pointerUp(document, { clientX: 110, clientY: 110 });
    // The drag sensor still intercepts clicks on the document after pointerup.
    // Wait for normal clicks before the next test opens a menu.
    const clicked = vi.fn();
    document.body.addEventListener("click", clicked, { once: true });
    await waitFor(() => {
      fireEvent.click(document.body);
      expect(clicked).toHaveBeenCalled();
    });
    expect(api.bulkMoveFavorites.mock.calls).toEqual(move ? [[["f"], projectId]] : []);
    const rows = client.getQueryData<Favorite[]>(["favorites", "list", "u1"]);
    expect(rows?.[0].project_ids).toEqual(move ? [projectId] : ["p1", "p2"]);
    // A screen reader hears the toast, never the internal ids of the drag.
    expect(document.body.textContent).not.toMatch(/draggable item f|droppable area/i);
  });

  it("moves nothing when a drop is over a project that is scrolled out of the list", async () => {
    api.listFavorites.mockResolvedValue([fav({ project_ids: ["p1"] })]);
    api.listFavoriteProjects.mockResolvedValueOnce(["Personal", "Work"].map((name, i) => ({
      id: `p${i + 1}`, name, color: "blue", sort_order: i, is_default: !i, created_at: null,
    })));
    api.bulkMoveFavorites.mockClear();
    await renderPage();
    const expand = screen.queryByRole("button", { name: "Expand projects" });
    if (expand) fireEvent.click(expand);
    const handle = await screen.findByTitle("Drag to project");
    const hidden = (await screen.findByText("Work")).closest("button");
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      if (this === hidden) return new DOMRect(100, 10, 120, 40);
      return this.contains(handle) ? new DOMRect(300, 100, 120, 40) : new DOMRect();
    });
    // The site header shows at this point.
    document.elementsFromPoint = () => [handle, document.body];
    onTestFinished(() => { Reflect.deleteProperty(document, "elementsFromPoint"); });
    fireEvent.pointerDown(handle, { isPrimary: true, button: 0, clientX: 310, clientY: 110 });
    fireEvent.pointerMove(document, { clientX: 295, clientY: 110 });
    fireEvent.pointerMove(document, { clientX: 110, clientY: 20 });
    fireEvent.pointerUp(document, { clientX: 110, clientY: 20 });
    const clicked = vi.fn();
    document.body.addEventListener("click", clicked, { once: true });
    await waitFor(() => {
      fireEvent.click(document.body);
      expect(clicked).toHaveBeenCalled();
    });
    expect(api.bulkMoveFavorites).not.toHaveBeenCalled();
  });

  it("keeps the drag handle away from the keyboard and screen readers", async () => {
    api.listFavorites.mockResolvedValue([fav({})]);
    await renderPage();
    const handle = await screen.findByTitle("Drag to project");
    expect(handle.getAttribute("aria-hidden")).toBe("true");
    expect(handle.tabIndex).toBe(-1);
  });

  it.each(["Remove tag Review", /^Edit tags/])("moves focus to the next row when %s takes a row out of the filter", async (control) => {
    const tag = { id: "t", name: "Review", color: "blue", created_at: null } as const;
    api.listTags.mockResolvedValueOnce([tag]);
    api.listFavorites.mockResolvedValue(["a", "b"].map(id => fav({ id, item_uuid: id, tags: [tag] })));
    let finish!: () => void;
    api.bulkUpdateFavoriteTags.mockImplementationOnce(() => new Promise(resolve => {
      finish = () => resolve({ action: "remove", tag_ids: ["t"], favorite_ids: ["a"], updated: 1, tags_by_favorite: { a: [] } });
    }));
    await renderPage();
    fireEvent.click(screen.getByLabelText("Open filters"));
    const filter = await screen.findByRole("button", { name: "Review" });
    fireEvent.click(filter);
    fireEvent.keyDown(filter, { key: "Escape" });
    await screen.findByText("2 of 2 shown");
    const press = (button: HTMLElement) => {
      button.focus();
      fireEvent.click(button);
    };
    press(screen.getAllByRole("button", { name: control })[0]);
    if (control !== "Remove tag Review") press(await screen.findByRole("button", { name: "Review", pressed: true }));
    const [, next] = screen.getAllByRole("button", { name: /^Remove favorite/, hidden: true });
    await waitFor(() => expect(api.bulkUpdateFavoriteTags).toHaveBeenCalled());
    // The control goes at once and the row goes when the save is done.
    await new Promise(resolve => setTimeout(resolve, 5));
    await act(async () => finish());
    await screen.findByText("1 of 2 shown");
    await waitFor(() => expect(document.activeElement).toBe(next));
  });

  it.each(["Clear", "Move"])("moves focus to the current tab when %s takes the bulk bar away", async (action) => {
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
    api.listFavorites.mockResolvedValue([fav({})]);
    api.listFavoriteProjects.mockResolvedValueOnce([
      { id: "p2", name: "Work", color: "blue", sort_order: 0, is_default: true, created_at: null },
    ]);
    api.bulkMoveFavorites.mockResolvedValue({ favorite_ids: ["f"], project_id: "p2", moved: 1 });
    await renderPage();
    fireEvent.click(screen.getByLabelText("Select all visible favorites"));
    if (action === "Move") {
      fireEvent.keyDown(screen.getByLabelText("Move selected favorites to project"), { key: "ArrowDown" });
      fireEvent.click(await screen.findByRole("option", { name: "Work" }));
    }
    const button = await screen.findByRole("button", { name: action });
    button.focus();
    fireEvent.click(button);
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("tab", { name: "All (1)" })));
    expect(screen.queryByText("1 selected")).toBeNull();
  });

  it("keeps filtered rows while refetching and reports missing metadata before declaring an empty list", async () => {
    const a = { agreement_uuid: "a", year: 2021, acquirer: "Buyer", target: "Target", transaction_price_total: null };
    api.listFavorites.mockResolvedValue(["a", "b"].map(id =>
      fav({ id, agreement_uuid: id, item_type: "agreement", item_uuid: id })));
    let finish!: () => void;
    vi.mocked(fetchAgreementMetadataBatch)
      .mockResolvedValueOnce({ a, b: { ...a, agreement_uuid: "b" } })
      .mockImplementationOnce(() => new Promise(resolve => { finish = () => resolve({}); }))
      .mockResolvedValueOnce({ a });
    const client = await renderPage();
    fireEvent.click(screen.getByRole("button", { name: "Open filters" }));
    fireEvent.change(screen.getByLabelText("Minimum year"), { target: { value: "2020" } });
    fireEvent.keyDown(screen.getByLabelText("Minimum year"), { key: "Escape" });
    await screen.findByText("2 of 2 shown");
    act(() => client.setQueryData<Favorite[]>(["favorites", "list", "u1"], rows => rows?.slice(0, 1)));
    expect(await screen.findByText("1 of 1 shown")).toBeTruthy();
    await act(async () => finish());
    fireEvent.click(await screen.findByRole("button", { name: "Retry deal details" }));
    expect(screen.queryByText("No favorites match these filters")).toBeNull();
    expect(await screen.findByText("1 of 1 shown")).toBeTruthy();
  });

  it("asks again for section details on the next visit after a failed request", async () => {
    api.listFavorites.mockResolvedValue([fav({ item_uuid: "s1" })]);
    const details = {
      section_uuid: "s1", agreement_uuid: "a", section_title: "Escrow", article_title: null,
      xml: "<p>The escrow agent holds the funds.</p>", section_standard_id: [], standard_id_labels: {},
    };
    const real = await vi.importActual<typeof import("@/components/favorites/api")>("@/components/favorites/api");
    vi.mocked(fetchSectionDetailsBatch).mockImplementationOnce(real.fetchSectionDetailsBatch)
      .mockImplementationOnce(real.fetchSectionDetailsBatch);
    let reachable = false;
    vi.stubGlobal("fetch", async () => {
      if (!reachable) throw new TypeError("Failed to fetch");
      return new Response(JSON.stringify({ sections: { s1: details } }), { headers: { "Content-Type": "application/json" } });
    });
    onTestFinished(() => { vi.unstubAllGlobals(); });
    // The app keeps the provider when the page closes. A new provider would clear the cache.
    const client = new QueryClient();
    const page = (open: boolean) => (
      <QueryClientProvider client={client}>
        <MemoryRouter><FavoritesProvider>{open && <FavoritesPage />}</FavoritesProvider></MemoryRouter>
      </QueryClientProvider>
    );
    const { rerender } = render(page(true));
    expect(await screen.findByText("Details unavailable")).toBeTruthy();
    rerender(page(false));
    reachable = true;
    rerender(page(true));
    expect(await screen.findByText("The escrow agent holds the funds.")).toBeTruthy();
  });

  it("settles a deal that is no longer available and keeps its row, note and remove action", async () => {
    const a = { agreement_uuid: "a", year: 2021, acquirer: "Buyer", target: "Target", transaction_price_total: null };
    vi.mocked(fetchAgreementMetadataBatch).mockResolvedValueOnce({ a, gone: null });
    api.listFavorites.mockResolvedValue([
      fav({ id: "1", agreement_uuid: "a", item_type: "agreement", item_uuid: "a" }),
      fav({
        id: "2", agreement_uuid: "gone", item_type: "agreement", item_uuid: "gone", note: "Read the escrow terms",
        context: { target: "Old target", acquirer: "Old buyer" },
      }),
    ]);
    await renderPage();
    expect(await screen.findByText("This agreement is no longer available.")).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Old target — Old buyer" })).toBeTruthy();
    expect(screen.getByText("Read the escrow terms")).toBeTruthy();
    expect(screen.getAllByRole("button", { name: /^Remove favorite/ })).toHaveLength(2);
    expect(screen.getAllByRole("link", { name: /^Open / }).map((link) => link.getAttribute("href")))
      .toEqual(["/agreements/a?from=%2Ffavorites"]);

    fireEvent.click(screen.getByRole("button", { name: "Open filters" }));
    fireEvent.change(screen.getByLabelText("Minimum year"), { target: { value: "2020" } });
    fireEvent.keyDown(screen.getByLabelText("Minimum year"), { key: "Escape" });
    expect(await screen.findByText("1 of 2 shown")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Retry deal details" })).toBeNull();
  });

  it.each(["Move", "Copy"])("%s keeps each batch's assignments after a late reconnect refresh", async (action) => {
    const original = ["a", "b", "c"].map(id => fav({ id, item_uuid: id }));
    api.listFavorites.mockResolvedValue(original);
    api.listFavoriteProjects.mockResolvedValueOnce([
      { id: "p2", name: "Work", color: "blue", sort_order: 0, is_default: false, created_at: null },
    ]);
    api.bulkMoveFavorites.mockImplementation(async ids => ({
      favorite_ids: ids, project_id: "p2", moved: ids.length,
    }));
    api.bulkCopyFavorites.mockImplementation(async ids => ({
      favorite_ids: ids, project_ids: ["p2"], copied: ids.length,
    }));
    const client = await renderPage();
    fireEvent.click(screen.getByLabelText("Select all visible favorites"));
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
    fireEvent.keyDown(screen.getByLabelText(`${action} selected favorites to project`), { key: "ArrowDown" });
    fireEvent.click(await screen.findByRole("option", { name: "Work" }));
    const finishRefresh = await delayReconnect(original);
    fireEvent.click(screen.getByRole("button", { name: action }));
    await waitFor(() => expect(screen.queryByText("3 selected")).toBeNull());
    await finishRefresh();
    const move = action === "Move";
    const request = move ? api.bulkMoveFavorites : api.bulkCopyFavorites;
    const destination = move ? "p2" : ["p2"];
    expect(request.mock.calls).toEqual([[["a", "b"], destination], [["c"], destination]]);
    const rows = client.getQueryData<Favorite[]>(["favorites", "list", "u1"]);
    expect(rows?.map(f => f.project_ids)).toEqual(Array(3).fill(move ? ["p2"] : ["p1", "p2"]));
  });

  it.each(["reopen", "session check"])("keeps only completed batches after a %s", async (mode) => {
    const client = new QueryClient();
    const page = (open: boolean) => (
      <QueryClientProvider client={client}>
        <MemoryRouter>
          <Activity mode={open ? "visible" : "hidden"}>
            <FavoritesProvider>{(open || mode === "session check") && <FavoritesPage />}</FavoritesProvider>
          </Activity>
        </MemoryRouter>
      </QueryClientProvider>
    );
    const original = ["a", "b", "c"].map(id => fav({ id, item_uuid: id }));
    api.listFavorites.mockResolvedValue(original);
    api.listFavoriteProjects.mockResolvedValueOnce([
      { id: "p2", name: "Work", color: "blue", sort_order: 0, is_default: false, created_at: null },
    ]);
    let confirm!: () => void;
    api.bulkMoveFavorites.mockImplementationOnce(async ids => {
      await new Promise<void>(resolve => { confirm = resolve; });
      return { favorite_ids: ids, project_id: "p2", moved: ids.length };
    });
    const { rerender } = render(page(true));
    await screen.findByText("3 of 3 shown");
    fireEvent.click(screen.getByLabelText("Select all visible favorites"));
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
    fireEvent.keyDown(screen.getByLabelText("Move selected favorites to project"), { key: "ArrowDown" });
    fireEvent.click(await screen.findByRole("option", { name: "Work" }));
    fireEvent.click(screen.getByRole("button", { name: "Move" }));
    await waitFor(() => expect(api.bulkMoveFavorites).toHaveBeenCalledOnce());
    rerender(page(false));
    if (mode === "session check") {
      api.listFavorites.mockResolvedValue(original.map((row, i) =>
        i < 2 ? { ...row, project_id: "p2", project_ids: ["p2"] } : row,
      ));
      await act(async () => confirm());
    }
    rerender(page(true));
    await screen.findByText("3 of 3 shown");
    if (mode === "reopen") await act(async () => confirm());
    else {
      expect(screen.getByLabelText(/all visible favorites/)).toHaveProperty("disabled", false);
      expect(screen.getByText("1 selected")).toBeTruthy();
    }
    const rows = client.getQueryData<Favorite[]>(["favorites", "list", "u1"]);
    expect(rows?.map(row => row.project_id)).toEqual(["p2", "p2", "p1"]);
    expect(api.bulkMoveFavorites).toHaveBeenCalledExactlyOnceWith(["a", "b"], "p2");
  });

  it("keeps successful tag batches and retries only the remaining selection", async () => {
    const tag = { id: "t", name: "Review", color: "amber" } as const;
    api.listTags.mockResolvedValueOnce([tag]);
    const original = ["a", "b", "c"].map(id => fav({ id, item_uuid: id }));
    api.listFavorites.mockResolvedValue(original);
    const response = (ids: string[]) => ({
      favorite_ids: ids, action: "add", tag_ids: ["t"], updated: ids.length,
      tags_by_favorite: Object.fromEntries(ids.map(id => [id, [tag]])),
    });
    api.bulkUpdateFavoriteTags.mockResolvedValueOnce(response(["a", "b"]))
      .mockRejectedValueOnce(new Error("The server is busy.")).mockResolvedValueOnce(response(["c"]));
    const client = await renderPage();
    fireEvent.click(screen.getByLabelText("Select all visible favorites"));
    fireEvent.click(screen.getByText("Apply/remove tags"));
    fireEvent.click(await screen.findByRole("button", { name: "Review" }));
    const finishRefresh = await delayReconnect(original);
    fireEvent.click(screen.getByRole("button", { name: "Apply" }));
    expect(await screen.findByText("1 selected")).toBeTruthy();
    await finishRefresh();
    expect(mocks.toast).toHaveBeenCalledWith(expect.objectContaining({
      description: "The server is busy. Updated 2 of 3 favorites. Retry the remaining selection.",
    }));
    const tagCounts = () => client.getQueryData<Favorite[]>(["favorites", "list", "u1"])?.map(f => f.tags.length);
    expect(tagCounts()).toEqual([1, 1, 0]);
    fireEvent.click(screen.getByRole("button", { name: "Apply" }));
    await waitFor(() => expect(tagCounts()).toEqual([1, 1, 1]));
    expect(api.bulkUpdateFavoriteTags.mock.calls).toEqual(
      [["a", "b"], ["c"], ["c"]].map(ids => [ids, ["t"], "add", expect.any(Function)]),
    );
  });

  it("shows the tags that were saved before a long change failed", async () => {
    const tag = { id: "t", name: "Review", color: "amber" } as const;
    api.listTags.mockResolvedValueOnce([tag]);
    api.listFavorites.mockResolvedValue([fav({})]);
    api.bulkUpdateFavoriteTags.mockImplementationOnce(async (favorite_ids, tag_ids, action, onPartSaved) => {
      onPartSaved?.({ action, favorite_ids, tag_ids, updated: 1, tags_by_favorite: { f: [tag] } });
      throw new Error("The server is busy.");
    });
    const client = await renderPage();
    fireEvent.click(screen.getByLabelText("Select all visible favorites"));
    fireEvent.click(screen.getByText("Apply/remove tags"));
    fireEvent.click(await screen.findByRole("button", { name: "Review" }));
    fireEvent.click(screen.getByRole("button", { name: "Apply" }));

    await waitFor(() => expect(mocks.toast).toHaveBeenCalledWith(expect.objectContaining({
      title: "Couldn't update tags",
    })));
    expect(client.getQueryData<Favorite[]>(["favorites", "list", "u1"])?.[0].tags).toEqual([tag]);
    expect(screen.getByText("1 selected")).toBeTruthy();
  });

  const gone = (name: string) => new ApiError({ status: 404, code: "not_found", message: `One or more ${name} not found.` });

  it("reads the lists again when a bulk action names an item that another device removed", async () => {
    const tag = { id: "t", name: "Review", color: "amber" } as const;
    api.listTags.mockResolvedValueOnce([tag]).mockResolvedValueOnce([tag]);
    api.listFavorites
      .mockResolvedValueOnce(["a", "b"].map(id => fav({ id, item_uuid: id })))
      .mockResolvedValue([fav({ id: "b", item_uuid: "b" })]);
    api.bulkUpdateFavoriteTags.mockRejectedValueOnce(gone("favorites")).mockResolvedValueOnce({
      favorite_ids: ["b"], action: "add", tag_ids: ["t"], updated: 1, tags_by_favorite: { b: [tag] },
    });
    await renderPage();
    fireEvent.click(screen.getByLabelText("Select all visible favorites"));
    fireEvent.click(screen.getByText("Apply/remove tags"));
    fireEvent.click(await screen.findByRole("button", { name: "Review" }));
    fireEvent.click(screen.getByRole("button", { name: "Apply" }));
    expect(await screen.findByText("1 selected")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Apply" }));
    await waitFor(() => expect(api.bulkUpdateFavoriteTags.mock.calls).toEqual(
      [["a", "b"], ["b"]].map(ids => [ids, ["t"], "add", expect.any(Function)]),
    ));
  });

  it("gives back only the unsaved note of an item that another device removed", async () => {
    api.listTags.mockResolvedValueOnce([{ id: "t", name: "Review", color: "amber" }]);
    api.listFavorites
      .mockResolvedValueOnce(["a", "b", "c"].map(id => fav({ id, item_uuid: id, note: id === "c" ? "Saved" : null })))
      .mockResolvedValue([fav({ id: "b", item_uuid: "b" })]);
    api.bulkUpdateFavoriteTags.mockRejectedValueOnce(gone("favorites"));
    await renderPage();
    for (const text of ["Ask about the escrow", "Still here"]) {
      fireEvent.click(screen.getAllByRole("button", { name: /^Add a note/ })[0]);
      fireEvent.change(screen.getAllByRole("textbox", { name: /^Note for/ }).at(-1)!, { target: { value: text } });
    }
    // An editor without a change has nothing to give back.
    fireEvent.click(screen.getByRole("button", { name: /^Edit note/ }));
    fireEvent.click(screen.getByLabelText("Select all visible favorites"));
    fireEvent.click(screen.getByText("Apply/remove tags"));
    fireEvent.click(await screen.findByRole("button", { name: "Review" }));
    fireEvent.click(screen.getByRole("button", { name: "Apply" }));
    await screen.findByText("1 of 1 shown");
    expect(screen.getByRole("textbox", { name: /^Note for/, hidden: true })).toHaveProperty("value", "Still here");
    const returned = mocks.toast.mock.calls.filter(([{ title }]) => title === "Couldn’t save your note");
    expect(returned.map(([{ action }]) => action.props.value)).toEqual(["Ask about the escrow"]);
  });

  it("drops a chosen tag that another device removed", async () => {
    api.listFavorites.mockResolvedValue([fav({})]);
    api.listTags.mockResolvedValueOnce([{ id: "t", name: "Review", color: "amber" }]);
    api.bulkUpdateFavoriteTags.mockRejectedValueOnce(gone("tags"));
    await renderPage();
    fireEvent.click(screen.getByLabelText("Select all visible favorites"));
    fireEvent.click(screen.getByText("Apply/remove tags"));
    fireEvent.click(await screen.findByRole("button", { name: "Review" }));
    const apply = screen.getByRole("button", { name: "Apply" });
    fireEvent.click(apply);
    await waitFor(() => expect(screen.queryByRole("button", { name: "Review" })).toBeNull());
    await waitFor(() => expect(apply.getAttribute("aria-disabled")).toBe("true"));
    fireEvent.click(apply);
    expect(api.bulkUpdateFavoriteTags).toHaveBeenCalledOnce();
  });

  it("offers another destination when a project to delete lost its first one", async () => {
    const project = { id: "p1", name: "Gone", color: "blue", sort_order: 0, is_default: false, created_at: null } as const;
    const work = { ...project, id: "p2", name: "Work", sort_order: 1 };
    const other = { ...project, id: "p3", name: "Other", sort_order: 2 };
    api.listFavorites.mockResolvedValue([fav({ project_id: "p2" })]);
    api.listFavoriteProjects.mockResolvedValueOnce([project, work, other]).mockResolvedValueOnce([work, other]);
    api.deleteProject.mockReset().mockRejectedValueOnce(gone("projects"))
      .mockResolvedValueOnce({ deleted: true, reassigned_to_project_id: "p3", moved: 1 });
    await renderPage();
    fireEvent.click(await screen.findByRole("button", { name: "Delete project Work" }));
    expect(screen.getByRole("alertdialog").textContent).toContain('moves its favorites to "Gone"');
    fireEvent.click(screen.getByRole("button", { name: "Delete project" }));
    await waitFor(() => expect(screen.getByRole("alertdialog").textContent).toContain('moves its favorites to "Other"'));
    fireEvent.click(screen.getByRole("button", { name: "Delete project" }));
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull());
    expect(api.deleteProject.mock.calls).toEqual([["p2", "p1"], ["p2", "p3"]]);
  });

  it("shows the items again when another device removed the tag of a filter", async () => {
    const tag = { id: "t", name: "Review", color: "amber" } as const;
    api.listTags.mockResolvedValueOnce([tag]);
    api.listFavorites
      .mockResolvedValueOnce([fav({ id: "a", item_uuid: "a", tags: [tag] }), fav({ id: "b", item_uuid: "b" })])
      .mockResolvedValue(["a", "b"].map(id => fav({ id, item_uuid: id })));
    api.bulkUpdateFavoriteTags.mockRejectedValueOnce(gone("tags"));
    await renderPage();
    fireEvent.click(screen.getByRole("button", { name: "Open filters" }));
    fireEvent.click(await screen.findByRole("button", { name: "Review" }));
    fireEvent.keyDown(screen.getByLabelText("Minimum year"), { key: "Escape" });
    await screen.findByText("1 of 2 shown");
    fireEvent.click(screen.getByLabelText("Remove tag Review"));
    expect(await screen.findByText("2 of 2 shown")).toBeTruthy();
  });

  it("clears the chosen destination when its project is gone", async () => {
    const project = { id: "p1", name: "Work", color: "blue", sort_order: 0, is_default: true, created_at: null } as const;
    api.listFavorites.mockResolvedValue([fav({})]);
    api.listFavoriteProjects.mockResolvedValueOnce([project, { ...project, id: "p2", name: "Old" }]).mockResolvedValueOnce([project]);
    api.bulkMoveFavorites.mockRejectedValueOnce(gone("projects"));
    await renderPage();
    fireEvent.click(await screen.findByRole("button", { name: /^Old/ }));
    fireEvent.click(screen.getByRole("button", { name: /^All projects/ }));
    fireEvent.click(screen.getByLabelText("Select all visible favorites"));
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
    fireEvent.keyDown(screen.getByLabelText("Move selected favorites to project"), { key: "ArrowDown" });
    fireEvent.click(await screen.findByRole("option", { name: "Old" }));
    const move = screen.getByRole("button", { name: "Move" });
    fireEvent.click(move);
    await waitFor(() => expect(screen.queryByRole("button", { name: /^Old/ })).toBeNull());
    expect(move.getAttribute("aria-disabled")).toBe("true");
    fireEvent.click(move);
    expect(api.bulkMoveFavorites).toHaveBeenCalledOnce();
  });

  it("shows a new project whose answer was lost", async () => {
    const project = { id: "p1", name: "Work", color: "blue", sort_order: 0, is_default: true, created_at: null } as const;
    api.listFavorites.mockResolvedValue([fav({})]);
    api.listFavoriteProjects.mockResolvedValueOnce([project]).mockResolvedValueOnce([project, { ...project, id: "p2", name: "New" }]);
    api.createProject.mockRejectedValueOnce(new ApiError({ status: 0, code: "network", message: "Unable to reach the server." }));
    await renderPage();
    const input = screen.getByLabelText("New project name");
    fireEvent.change(input, { target: { value: "New" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(await screen.findByRole("button", { name: "Edit project New" })).toBeTruthy();
  });

  it("loads current rows when a tag is renamed before the initial list arrives", async () => {
    const original = { id: "t", name: "Review", color: "amber" } as const;
    const updated = { ...original, name: "Reviewed" };
    api.listTags.mockResolvedValueOnce([original]);
    api.patchTag.mockResolvedValueOnce(updated);
    let finish!: () => void;
    api.listFavorites
      .mockImplementationOnce(() => new Promise(resolve => { finish = () => resolve([fav({ tags: [original] })]); }))
      .mockResolvedValueOnce([fav({ tags: [updated] })]);
    mountPage();
    fireEvent.click(await screen.findByRole("button", { name: "Open tag manager" }));
    fireEvent.click(await screen.findByRole("button", { name: "Edit tag Review" }));
    const input = screen.getByLabelText("Tag name for Review");
    fireEvent.change(input, { target: { value: updated.name } });
    fireEvent.keyDown(input, { key: "Enter" });
    await screen.findByRole("button", { name: "Edit tag Reviewed" });
    await act(async () => finish());
    expect(await screen.findByLabelText("Remove tag Reviewed")).toBeTruthy();
  });

  it("starts with the new account's entire list and clears private filters after a switch", async () => {
    const client = new QueryClient();
    const page = () => (
      <QueryClientProvider client={client}>
        <MemoryRouter><FavoritesProvider><FavoritesPage /></FavoritesProvider></MemoryRouter>
      </QueryClientProvider>
    );
    api.listFavorites.mockResolvedValueOnce([fav({ note: "Private note" })]);
    const { rerender } = render(page());
    expect(await screen.findByText("Private note")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Open filters" }));
    fireEvent.change(screen.getByLabelText("Target filter"), { target: { value: "Private target" } });
    api.listFavorites.mockResolvedValueOnce([fav({ id: "second", note: "New account" })]);
    mocks.userId = "u2";
    rerender(page());
    expect(screen.queryByText("Private note")).toBeNull();
    expect(await screen.findByText("New account")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Open filters" }));
    expect(screen.getByLabelText("Target filter")).toHaveProperty("value", "");
  });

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

  it("lets the selection bar scroll away in a short window, by the rule of the site header", async () => {
    api.listFavorites.mockResolvedValue([fav({})]);
    await renderPage();
    fireEvent.click(screen.getByLabelText("Select all visible favorites"));
    const bar = screen.getByText("1 selected").parentElement!;
    expect(bar.className).toContain("sticky top-16");
    expect(bar.className).toContain("[@media(height<32rem)]:static");
  });

  it("uses the phone text size of the shared input in each text field, so iOS does not zoom in", async () => {
    api.listFavorites.mockResolvedValue([fav({})]);
    api.listFavoriteProjects.mockResolvedValueOnce([
      { id: "p1", name: "Work", color: "blue", sort_order: 0, is_default: true, created_at: null },
    ]);
    api.listTags.mockResolvedValueOnce([{ id: "t", name: "Review", color: "blue", created_at: null }]);
    await renderPage();
    fireEvent.click(screen.getByLabelText("Select all visible favorites"));
    const seen = new Set<string>();
    for (const name of ["Edit project Work", "Open tag manager", "Edit tag Review", "Open filters", "Apply/remove tags", /^Add tags/]) {
      fireEvent.click(await screen.findByRole("button", { name, hidden: true }));
      for (const field of document.querySelectorAll<HTMLInputElement>("input:not([type=checkbox])")) {
        const label = field.getAttribute("aria-label") ?? field.labels?.[0]?.textContent ?? "";
        seen.add(label);
        expect([label, field.classList.contains("text-base"), field.classList.contains("text-sm")]).toEqual([label, true, false]);
      }
    }
    expect([...seen].sort()).toEqual([
      "Acquirer filter", "Maximum year", "Minimum year", "New bulk tag name", "New project name", "New tag name",
      "Project name for Work", "Tag name for Review", "Target filter",
    ]);
  });

  it("names the item of each row control for assistive technology", async () => {
    api.listFavorites.mockResolvedValue([
      fav({ id: "1", agreement_uuid: "a", context: { target: "Acme", acquirer: "Buyer" } }),
      fav({ id: "2", agreement_uuid: "b", context: { target: "Beta" }, note: "Compare" }),
    ]);
    await renderPage();
    const names = Array.from(document.querySelectorAll<HTMLElement>("[data-saved-row]"), (row) =>
      Array.from(row.querySelectorAll("a, button"), (control) => control.getAttribute("aria-label") ?? control.textContent));
    expect(names).toEqual([
      ["Select Acme — Buyer", "Add tags for Acme — Buyer", "Add a note for Acme — Buyer", "Open Acme — Buyer", "Remove favorite: Acme — Buyer"],
      ["Select Beta", "Add tags for Beta", "Edit note for Beta", "Open Beta", "Remove favorite: Beta"],
    ]);
    // The words on the page stay short.
    expect(screen.getAllByText("Add tags")).toHaveLength(2);
    expect(screen.getAllByText("Open")).toHaveLength(2);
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

  it("distinguishes tax clauses from the same deal and opens each source section", async () => {
    const clause = { item_type: "tax_clause", agreement_uuid: "agr-1" } as const;
    api.listFavorites.mockResolvedValue([
      fav({
        ...clause, id: "a", item_uuid: "clause-1",
        context: {
          target: "Acme", section_uuid: "sec-1", section_title: "Tax matters",
          clause_type_label: "Transfer taxes", anchor_label: "(a)",
          clause_text: "Buyer shall pay all transfer taxes.",
        },
      }),
      fav({
        ...clause, id: "b", item_uuid: "clause-2",
        context: {
          target: "Acme", section_uuid: "sec-2", section_title: "Cooperation",
          clause_text: "Seller shall provide all returns.",
        },
      }),
    ]);
    await renderPage();
    expect(screen.getByText(/Transfer taxes.*Tax matters.*Clause \(a\)/)).toBeTruthy();
    expect(screen.getByText("Buyer shall pay all transfer taxes.")).toBeTruthy();
    expect(screen.getByText("Cooperation")).toBeTruthy();
    expect(screen.getByText("Seller shall provide all returns.")).toBeTruthy();
    expect(screen.getAllByRole("link", { name: /^Open / }).map((link) => link.getAttribute("href"))).toEqual([
      "/agreements/agr-1?from=%2Ffavorites&focusSectionUuid=sec-1",
      "/agreements/agr-1?from=%2Ffavorites&focusSectionUuid=sec-2",
    ]);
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
    expect(screen.getByRole("link", { name: /^Open / }).getAttribute("href")).toBe(
      "/agreements/agr-1?from=%2Ffavorites&focusSectionUuid=sec-1#excerpt=excerpt",
    );
    expect(screen.getByText("Compare")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /^Edit note/ }));
    fireEvent.change(screen.getByRole("textbox", { name: "Note for Acme" }), {
      target: { value: "Reviewed" },
    });
    fireEvent.keyDown(screen.getByRole("textbox", { name: "Note for Acme" }), { key: "Enter" });
    expect(await screen.findByText("Reviewed")).toBeTruthy();
    expect(api.patchFavorite).toHaveBeenCalledWith("excerpt", { note: "Reviewed", base_note: "Compare" });
    fireEvent.click(screen.getByRole("button", { name: /^Remove favorite/ }));
    expect(screen.getByRole("alertdialog").textContent).toContain("Saved excerpts");
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.getByRole("blockquote").textContent).toBe(quote);
  });

  it("clears the reader star when removing a favorite from this page", async () => {
    api.listFavorites.mockResolvedValue([fav({ id: "a", item_uuid: "s1" })]);
    api.favoritesExists.mockResolvedValue({ s1: "a" });
    api.deleteFavorite.mockResolvedValue(undefined);
    await renderPage(true);
    const star = await screen.findByRole("button", { name: /^Edit favorite/ });
    fireEvent.click(screen.getByRole("button", { name: /^Remove favorite/ }));
    expect(api.deleteFavorite).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Remove from favorites" }));
    expect((await screen.findByText("No favorites yet")).closest("[role=status]")).not.toBeNull();
    expect(api.deleteFavorite).toHaveBeenCalledWith("a");
    expect(star.getAttribute("aria-pressed")).toBe("false");
  });

  it("keeps loaded favorites visible if a background refresh fails", async () => {
    api.listFavorites.mockResolvedValueOnce([fav({})]).mockRejectedValueOnce(new Error("down"));
    const client = await renderPage();
    await act(() => client.refetchQueries({ queryKey: ["favorites", "list", "u1"] }));
    expect((await screen.findByRole("alert")).textContent).toContain("Couldn't refresh favorites");
    expect(screen.getByText("1 of 1 shown")).toBeTruthy();
  });

  it("distinguishes an unavailable list from an empty list and retries in place", async () => {
    api.listFavorites.mockRejectedValueOnce(new Error("down")).mockResolvedValue([fav({})]);
    await renderPage();

    expect(api.listFavorites).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("alert").textContent).toContain("Couldn't load favorites");
    expect(screen.queryByText("No favorites yet")).toBeNull();
    expect(screen.queryByText("0 of 0 shown")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("1 of 1 shown")).toBeTruthy();
    expect(api.listFavorites).toHaveBeenCalledTimes(2);
  });
});
