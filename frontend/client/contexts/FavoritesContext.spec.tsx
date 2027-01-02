// @vitest-environment jsdom
/**
 * Behavioral tests for FavoritesContext mutations: optimistic star/unstar
 * with rollback, existence-map dedupe, catalog mutations, and the
 * sign-out reset.
 */
import { createElement, type ReactNode } from "react";
import { QueryClient, QueryClientProvider, QueryObserver } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { Favorite, FavoriteTag } from "@/lib/favorites-api";
import { ApiError } from "@/lib/api/client";

vi.mock("@/lib/favorites-api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/favorites-api")>();
  return {
    ...actual,
    favoritesExists: vi.fn(),
    upsertFavorite: vi.fn(),
    deleteFavorite: vi.fn(),
    patchFavorite: vi.fn(),
    listFavoriteProjects: vi.fn(),
    createProject: vi.fn(),
    patchProject: vi.fn(),
    deleteProject: vi.fn(),
    listTags: vi.fn(),
    createTag: vi.fn(),
    patchTag: vi.fn(),
    deleteTag: vi.fn(),
    bulkUpdateFavoriteTags: vi.fn(),
  };
});

const mockUseAuth = vi.fn();
vi.mock("@/hooks/use-auth", () => ({
  useAuth: () => mockUseAuth(),
}));

import * as favoritesApi from "@/lib/favorites-api";
import {
  FavoritesProvider,
  useFavorites,
} from "@/contexts/FavoritesContext";
import { keys } from "@/lib/query-keys";

const api = vi.mocked(favoritesApi);
const swatchKey = [...keys.favorites.swatches("user-1"), "fav-1"];

function makeFavorite(overrides: Partial<Favorite> = {}): Favorite {
  return {
    id: "fav-1",
    project_id: "proj-1",
    project_ids: ["proj-1"],
    item_type: "section",
    item_uuid: "uuid-1",
    agreement_uuid: null,
    note: null,
    context: null,
    tags: [],
    created_at: null,
    updated_at: null,
    ...overrides,
  };
}

function makeTag(overrides: Partial<FavoriteTag> = {}): FavoriteTag {
  return { id: "tag-1", name: "alpha", color: "slate", ...overrides };
}

function createWrapper(
  queryClient = new QueryClient({
    defaultOptions: {
      queries: { refetchOnWindowFocus: false, retry: false, staleTime: 0 },
    },
  }),
) {
  return function Wrapper({ children }: { children: ReactNode }) {
    return createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(FavoritesProvider, null, children),
    );
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  mockUseAuth.mockReturnValue({ user: { id: "user-1" } });
});

describe("FavoritesContext star flow", () => {
  it("does not continue a split tag edit after switching accounts", async () => {
    const client = new QueryClient();
    const { result, rerender } = renderHook(() => useFavorites(), { wrapper: createWrapper(client) });
    const { updateFavoriteTags } = result.current;
    let finish!: () => void;
    api.bulkUpdateFavoriteTags.mockReturnValueOnce(new Promise(resolve => {
      finish = () => resolve({
        action: "add", favorite_ids: ["fav-1"], tag_ids: ["tag-1"], updated: 1,
        tags_by_favorite: { "fav-1": [makeTag()] },
      });
    }));
    const adding = updateFavoriteTags("fav-1", ["tag-1"], "add");
    mockUseAuth.mockReturnValue({ user: { id: "user-2" } });
    rerender();
    finish();
    await adding;
    await expect(updateFavoriteTags("fav-1", ["old"], "remove")).rejects.toThrow("Session changed");
    expect(api.bulkUpdateFavoriteTags).toHaveBeenCalledExactlyOnceWith(["fav-1"], ["tag-1"], "add", expect.any(Function));
    expect(client.getQueryData(swatchKey)).toBeUndefined();
  });

  it("keeps the tags that were saved before a long change failed", async () => {
    const client = new QueryClient();
    const { result } = renderHook(() => useFavorites(), { wrapper: createWrapper(client) });
    api.bulkUpdateFavoriteTags.mockImplementationOnce(async (favorite_ids, tag_ids, action, onPartSaved) => {
      onPartSaved?.({ action, favorite_ids, tag_ids, updated: 1, tags_by_favorite: { "fav-1": [makeTag()] } });
      throw new Error("offline");
    });

    await act(async () => {
      await expect(result.current.updateFavoriteTags("fav-1", ["tag-1"], "add")).rejects.toThrow("offline");
    });

    expect(client.getQueryData(swatchKey)).toEqual([makeTag()]);
  });

  it.each(["list", "excerpts"] as const)("shows a new excerpt after navigation to %s during save", async (view) => {
    const client = new QueryClient();
    const { result } = renderHook(() => useFavorites(), { wrapper: createWrapper(client) });
    const favorite = makeFavorite({ item_type: "excerpt", agreement_uuid: "a1" });
    api.upsertFavorite.mockResolvedValue({ favorite, created: true });
    const queryKey = keys.favorites[view]("user-1");
    let finish!: (rows: Favorite[]) => void;
    const first = new Promise<Favorite[]>((resolve) => { finish = resolve; });
    const queryFn = vi.fn().mockReturnValueOnce(first).mockResolvedValue([favorite]);
    const observer = new QueryObserver(client, { queryKey, queryFn });
    const unsubscribe = observer.subscribe(() => {});
    try {
      expect(queryFn).toHaveBeenCalledOnce();
      await act(async () => {
        await result.current.upsertFavorite({ item_type: "excerpt", item_uuid: favorite.item_uuid });
        finish([]);
      });
      await waitFor(() => expect(client.getQueryData(queryKey)).toEqual([favorite]));
    } finally {
      unsubscribe();
    }
  });

  it("upsertFavorite marks the item starred and caches its tags", async () => {
    const favorite = makeFavorite({ tags: [makeTag()], note: "Keep this note" });
    api.upsertFavorite.mockResolvedValue({ favorite, created: true });
    const client = new QueryClient();
    const { result } = renderHook(() => useFavorites(), {
      wrapper: createWrapper(client),
    });

    expect(result.current.isStarred("section", "uuid-1")).toBe(false);

    await act(async () => {
      const saved = await result.current.upsertFavorite({
        item_type: "section",
        item_uuid: "uuid-1",
        note: favorite.note,
      });
      expect(saved).toEqual({ ...favorite, created: true });
    });

    expect(result.current.isStarred("section", "uuid-1")).toBe(true);
    expect(result.current.favoriteIdFor("section", "uuid-1")).toBe("fav-1");
    expect(client.getQueryData(swatchKey)).toEqual([makeTag()]);
  });

  it("deleteFavorite unstars optimistically and rolls back on API failure", async () => {
    const client = new QueryClient();
    api.upsertFavorite.mockResolvedValue({
      favorite: makeFavorite({ tags: [makeTag()] }),
      created: true,
    });
    const { result } = renderHook(() => useFavorites(), {
      wrapper: createWrapper(client),
    });
    await act(async () => {
      await result.current.upsertFavorite({
        item_type: "section",
        item_uuid: "uuid-1",
      });
    });

    // Success path: optimistic removal sticks.
    api.deleteFavorite.mockResolvedValueOnce(undefined);
    await act(async () => {
      await result.current.deleteFavorite("section", "uuid-1", "fav-1");
    });
    expect(result.current.isStarred("section", "uuid-1")).toBe(false);
    expect(client.getQueryData(swatchKey)).toBeUndefined();

    // Failure path: re-star, then fail the delete; star and tags come back.
    await act(async () => {
      await result.current.upsertFavorite({
        item_type: "section",
        item_uuid: "uuid-1",
      });
    });
    api.deleteFavorite.mockRejectedValueOnce(new Error("boom"));
    await expect(
      act(async () => {
        await result.current.deleteFavorite("section", "uuid-1", "fav-1");
      }),
    ).rejects.toThrow("boom");
    expect(result.current.isStarred("section", "uuid-1")).toBe(true);
    expect(result.current.favoriteIdFor("section", "uuid-1")).toBe("fav-1");
    expect(client.getQueryData(swatchKey)).toEqual([makeTag()]);
  });

  it("ensureLoaded requests each uuid once and re-requests after a failure", async () => {
    api.favoritesExists.mockResolvedValue({ "uuid-1": "fav-1" });
    const { result } = renderHook(() => useFavorites(), {
      wrapper: createWrapper(),
    });

    expect(result.current.favoriteIdFor("section", "uuid-2")).toBeUndefined();
    act(() => {
      result.current.ensureLoaded("section", ["uuid-1", "uuid-2"]);
    });
    await waitFor(() =>
      expect(result.current.isStarred("section", "uuid-1")).toBe(true),
    );
    expect(api.favoritesExists).toHaveBeenCalledTimes(1);
    expect(result.current.favoriteIdFor("section", "uuid-2")).toBeNull();
    expect(api.favoritesExists).toHaveBeenCalledWith("section", [
      "uuid-1",
      "uuid-2",
    ]);

    // Same uuids again: deduped, no extra request.
    act(() => {
      result.current.ensureLoaded("section", ["uuid-1", "uuid-2"]);
    });
    expect(api.favoritesExists).toHaveBeenCalledTimes(1);

    // A failing batch frees its uuids for a later retry.
    api.favoritesExists.mockRejectedValueOnce(new Error("offline"));
    act(() => {
      result.current.ensureLoaded("section", ["uuid-3"]);
    });
    await waitFor(() => expect(api.favoritesExists).toHaveBeenCalledTimes(2));
    api.favoritesExists.mockResolvedValueOnce({ "uuid-3": "fav-3" });
    act(() => {
      result.current.ensureLoaded("section", ["uuid-3"]);
    });
    await waitFor(() =>
      expect(result.current.isStarred("section", "uuid-3")).toBe(true),
    );
    expect(api.favoritesExists).toHaveBeenCalledTimes(3);
  });

  it("batches stars from a results page per type, including overlapping requests", async () => {
    api.favoritesExists.mockResolvedValue({});
    const { result } = renderHook(() => useFavorites(), { wrapper: createWrapper() });
    const ids = Array.from({ length: 100 }, (_, i) => `id-${i}`);
    await act(async () => {
      for (const id of ids) result.current.ensureLoaded("agreement", [id]);
      result.current.ensureLoaded("section", ["id-0", "id-0", "", "id-1"]);
      result.current.ensureLoaded("agreement", ids);
    });
    expect(api.favoritesExists).toHaveBeenCalledTimes(2);
    expect(api.favoritesExists).toHaveBeenCalledWith("agreement", ids);
    expect(api.favoritesExists).toHaveBeenCalledWith("section", ["id-0", "id-1"]);
    expect(result.current.favoriteIdFor("agreement", "id-99")).toBeNull();
  });

  it("drops queued and in-flight lookups from the previous account", async () => {
    let finish!: (found: Record<string, string>) => void;
    api.favoritesExists.mockReturnValueOnce(new Promise(resolve => { finish = resolve; }));
    const { result, rerender } = renderHook(() => useFavorites(), { wrapper: createWrapper() });
    await act(async () => result.current.ensureLoaded("section", ["shared"]));
    result.current.ensureLoaded("section", ["queued"]);
    mockUseAuth.mockReturnValue({ user: { id: "user-2" } });
    rerender();
    api.favoritesExists.mockResolvedValue({ shared: "new" });
    await act(async () => {
      result.current.ensureLoaded("section", ["shared"]);
      finish({ shared: "old" });
    });
    expect(api.favoritesExists).toHaveBeenCalledTimes(2);
    expect(result.current.favoriteIdFor("section", "queued")).toBeUndefined();
    expect(result.current.favoriteIdFor("section", "shared")).toBe("new");
  });

  it("keeps a new star when an older batch reports it missing", async () => {
    let finish!: (found: Record<string, string>) => void;
    api.favoritesExists.mockReturnValueOnce(new Promise(resolve => { finish = resolve; }));
    const { result } = renderHook(() => useFavorites(), { wrapper: createWrapper() });
    await act(async () => result.current.ensureLoaded("section", ["uuid-1", "uuid-2"]));
    await act(async () => {
      result.current.ensureLoaded("section", ["uuid-1"]);
      result.current.cacheFavorite(makeFavorite());
      finish({ "uuid-2": "fav-2" });
    });
    expect(api.favoritesExists).toHaveBeenCalledOnce();
    expect(result.current.favoriteIdFor("section", "uuid-1")).toBe("fav-1");
    expect(result.current.favoriteIdFor("section", "uuid-2")).toBe("fav-2");
  });

  it("does not resurrect a removed favorite when a pending lookup finishes", async () => {
    let finish!: (result: Record<string, string>) => void;
    api.favoritesExists.mockReturnValueOnce(new Promise((resolve) => { finish = resolve; }));
    api.deleteFavorite.mockResolvedValueOnce(undefined);
    const { result } = renderHook(() => useFavorites(), { wrapper: createWrapper() });
    await act(async () => {
      result.current.ensureLoaded("section", ["uuid-1"]);
      await result.current.deleteFavorite("section", "uuid-1", "fav-1");
      finish({ "uuid-1": "fav-1" });
    });
    expect(result.current.favoriteIdFor("section", "uuid-1")).toBeNull();
  });

  it("resets star state when the user signs out", async () => {
    api.upsertFavorite.mockResolvedValue({
      favorite: makeFavorite(),
      created: true,
    });
    const { result, rerender } = renderHook(() => useFavorites(), {
      wrapper: createWrapper(),
    });
    await act(async () => {
      await result.current.upsertFavorite({
        item_type: "section",
        item_uuid: "uuid-1",
      });
    });
    expect(result.current.isStarred("section", "uuid-1")).toBe(true);

    mockUseAuth.mockReturnValue({ user: null });
    rerender();
    await waitFor(() =>
      expect(result.current.isStarred("section", "uuid-1")).toBe(false),
    );
  });

  it("keeps late tag and project responses out of a different account", async () => {
    const client = new QueryClient();
    const { result, rerender } = renderHook(() => useFavorites(), { wrapper: createWrapper(client) });
    let finish!: (tags: FavoriteTag[]) => void;
    api.listTags.mockReturnValue(new Promise((resolve) => { finish = resolve; }));
    api.listFavoriteProjects.mockResolvedValue([{
      id: "p", name: "Private", color: "blue", is_default: false, sort_order: 1, created_at: null,
    }]);
    act(() => result.current.ensureProjectsLoaded());
    await waitFor(() => expect(result.current.projects).toHaveLength(1));
    act(() => result.current.ensureTagsLoaded());
    await waitFor(() => expect(api.listTags).toHaveBeenCalledTimes(1));
    mockUseAuth.mockReturnValue({ user: { id: "user-2" } });
    rerender();
    expect(result.current.projects).toEqual([]);
    await act(async () => {
      finish([makeTag()]);
      await Promise.resolve();
    });
    api.listTags.mockResolvedValue([]);
    act(() => result.current.ensureTagsLoaded());
    await waitFor(() => expect(client.isFetching()).toBe(0));
    expect(result.current.tags).toEqual([]);
  });

  it("does not restore the previous account's star or tags when deletion fails", async () => {
    const client = new QueryClient();
    const { result, rerender } = renderHook(() => useFavorites(), { wrapper: createWrapper(client) });
    act(() => result.current.cacheFavorite(makeFavorite({ tags: [makeTag()] })));
    let reject!: (error: Error) => void;
    api.deleteFavorite.mockReturnValueOnce(new Promise((_, fail) => { reject = fail; }));
    let pending!: Promise<void>;
    act(() => { pending = result.current.deleteFavorite("section", "uuid-1", "fav-1"); });
    mockUseAuth.mockReturnValue({ user: { id: "user-2" } });
    rerender();
    await act(async () => {
      reject(new Error("offline"));
      await expect(pending).rejects.toThrow("offline");
    });
    expect(result.current.favoriteIdFor("section", "uuid-1")).toBeUndefined();
    expect(client.getQueryData(swatchKey)).toBeUndefined();
    expect(client.getQueryData([...keys.favorites.swatches("user-2"), "fav-1"])).toBeUndefined();
  });

  it("clears the star when another device has already removed the favorite", async () => {
    const client = new QueryClient();
    const { result } = renderHook(() => useFavorites(), { wrapper: createWrapper(client) });
    act(() => result.current.cacheFavorite(makeFavorite({ tags: [makeTag()] })));
    api.deleteFavorite.mockRejectedValueOnce(new ApiError({ status: 404, message: "Favorite not found." }));
    await act(async () => result.current.deleteFavorite("section", "uuid-1", "fav-1"));
    expect(result.current.favoriteIdFor("section", "uuid-1")).toBeNull();
    expect(client.getQueryData(swatchKey)).toBeUndefined();
  });
  it("drops the Favorites page's batched queries when the user changes", async () => {
    const queryClient = new QueryClient();
    const { rerender } = renderHook(() => useFavorites(), {
      wrapper: createWrapper(queryClient),
    });
    const metadataKey = keys.favorites.agreementMetadata(["agreement-1"]);
    const sectionsKey = keys.favorites.sectionDetails(["section-1"]);
    queryClient.setQueryData(metadataKey, { "agreement-1": null });
    queryClient.setQueryData(sectionsKey, { "section-1": null });

    mockUseAuth.mockReturnValue({ user: { id: "user-2" } });
    rerender();
    await waitFor(() => {
      expect(queryClient.getQueryData(metadataKey)).toBeUndefined();
      expect(queryClient.getQueryData(sectionsKey)).toBeUndefined();
    });
  });
});

describe("FavoritesContext catalogs", () => {
  it("restarts pending swatches on a tag rename and updates cached swatches in place", async () => {
    const client = new QueryClient();
    const { result } = renderHook(() => useFavorites(), { wrapper: createWrapper(client) });
    const otherKey = [...keys.favorites.swatches("user-1"), "fav-2"];
    client.setQueryData(otherKey, [makeTag()]);
    const updated = makeTag({ name: "Edited" });
    api.patchTag.mockResolvedValue(updated);
    let finish!: () => void;
    const first = new Promise<FavoriteTag[]>((resolve) => { finish = () => resolve([makeTag()]); });
    const queryFn = vi.fn().mockReturnValueOnce(first).mockResolvedValue([updated]);
    const observer = new QueryObserver(client, { queryKey: swatchKey, queryFn });
    const unsubscribe = observer.subscribe(() => {});
    try {
      await act(async () => {
        await result.current.updateTag(updated.id, { name: updated.name });
        finish();
      });
      await waitFor(() => expect(client.getQueryData(swatchKey)).toEqual([updated]));
      expect(client.getQueryData(otherKey)).toEqual([updated]);
      expect(queryFn).toHaveBeenCalledTimes(2);
    } finally {
      unsubscribe();
    }
  });

  it("keeps project and tag changes when a stale refresh finishes last", async () => {
    const project = {
      id: "p", name: "Old", color: "blue", is_default: false, sort_order: 1, created_at: null,
    } satisfies favoritesApi.FavoriteProject;
    const client = new QueryClient();
    api.listFavoriteProjects.mockResolvedValue([project]);
    api.listTags.mockResolvedValue([makeTag()]);
    const { result } = renderHook(() => useFavorites(), { wrapper: createWrapper(client) });
    act(() => {
      result.current.ensureProjectsLoaded();
      result.current.ensureTagsLoaded();
    });
    await waitFor(() => expect(result.current.projects).toHaveLength(1));
    await waitFor(() => expect(result.current.tags).toHaveLength(1));
    let finish!: () => void;
    const delayed = new Promise<void>((resolve) => { finish = resolve; });
    api.listFavoriteProjects.mockReturnValueOnce(delayed.then(() => [project]));
    api.listTags.mockReturnValueOnce(delayed.then(() => [makeTag()]));
    const refresh = client.refetchQueries({ queryKey: keys.favorites.all });
    expect(client.isFetching()).toBe(2);
    api.patchProject.mockResolvedValue({ ...project, name: "New" });
    api.deleteTag.mockResolvedValue(undefined);
    await act(async () => {
      await result.current.updateProject("p", { name: "New" });
      await result.current.removeTag("tag-1");
      finish();
      await refresh;
    });
    expect(client.getQueryData(keys.favorites.projects("user-1"))).toEqual([{ ...project, name: "New" }]);
    expect(client.getQueryData(keys.favorites.tags("user-1"))).toEqual([]);
  });

  it("retains the rest of the catalog when a tag is created during initial loading", async () => {
    const existing = makeTag();
    const created = { ...makeTag({ id: "b", name: "beta" }), created_at: null };
    let finish!: (tags: FavoriteTag[]) => void;
    api.listTags.mockReturnValueOnce(new Promise((resolve) => { finish = resolve; }))
      .mockResolvedValue([existing, created]);
    api.createTag.mockResolvedValue({ tag: created, created: true });
    const { result } = renderHook(() => useFavorites(), { wrapper: createWrapper() });
    act(() => result.current.ensureTagsLoaded());
    await waitFor(() => expect(api.listTags).toHaveBeenCalledTimes(1));
    await act(async () => {
      await result.current.createTag("beta", "slate");
      finish([existing]);
    });
    await waitFor(() => expect(result.current.tags).toEqual([existing, created]));
  });

  it("createTag inserts into the sorted tag catalog; removeTag also strips per-favorite caches", async () => {
    const client = new QueryClient();
    api.listTags.mockResolvedValue([makeTag({ id: "tag-b", name: "beta" })]);
    api.upsertFavorite.mockResolvedValue({
      favorite: makeFavorite({
        tags: [makeTag({ id: "tag-b", name: "beta" })],
      }),
      created: true,
    });
    const { result } = renderHook(() => useFavorites(), {
      wrapper: createWrapper(client),
    });

    act(() => {
      result.current.ensureTagsLoaded();
    });
    await waitFor(() => expect(result.current.tags).toHaveLength(1));

    api.createTag.mockResolvedValue({
      tag: { ...makeTag({ id: "tag-a", name: "alpha" }), created_at: null },
      created: true,
    });
    await act(async () => {
      await result.current.createTag("alpha", "slate");
    });
    // Catalog updates land via the React Query cache, whose observer
    // notifications are batched asynchronously — hence waitFor.
    await waitFor(() =>
      expect(result.current.tags.map((t) => t.name)).toEqual(["alpha", "beta"]),
    );

    await act(async () => {
      await result.current.upsertFavorite({
        item_type: "section",
        item_uuid: "uuid-1",
      });
    });
    expect(client.getQueryData(swatchKey)).toHaveLength(1);

    api.deleteTag.mockResolvedValue(undefined);
    await act(async () => {
      await result.current.removeTag("tag-b");
    });
    await waitFor(() =>
      expect(result.current.tags.map((t) => t.name)).toEqual(["alpha"]),
    );
    expect(client.getQueryData(swatchKey)).toEqual([]);
  });

  it("project create/update/remove keep the catalog sorted and consistent", async () => {
    api.listFavoriteProjects.mockResolvedValue([
      {
        id: "proj-1",
        name: "Default",
        color: "slate",
        sort_order: 0,
        is_default: true,
      } as favoritesApi.FavoriteProject,
    ]);
    const { result } = renderHook(() => useFavorites(), {
      wrapper: createWrapper(),
    });
    act(() => {
      result.current.ensureProjectsLoaded();
    });
    await waitFor(() => expect(result.current.projects).toHaveLength(1));

    api.createProject.mockResolvedValue({
      id: "proj-2",
      name: "Deals",
      color: "slate",
      sort_order: 1,
      is_default: false,
    } as favoritesApi.FavoriteProject);
    await act(async () => {
      await result.current.createProject("Deals", "slate");
    });
    await waitFor(() =>
      expect(result.current.projects.map((p) => p.id)).toEqual([
        "proj-1",
        "proj-2",
      ]),
    );

    api.patchProject.mockResolvedValue({
      id: "proj-2",
      name: "Renamed",
      color: "slate",
      sort_order: 1,
      is_default: false,
    } as favoritesApi.FavoriteProject);
    await act(async () => {
      await result.current.updateProject("proj-2", { name: "Renamed" });
    });
    await waitFor(() =>
      expect(result.current.projects[1]?.name).toBe("Renamed"),
    );

    api.deleteProject.mockResolvedValue({
      reassigned_to_project_id: "proj-1",
      moved: 2,
    } as Awaited<ReturnType<typeof favoritesApi.deleteProject>>);
    await act(async () => {
      await result.current.removeProject("proj-2", "proj-1");
    });
    await waitFor(() =>
      expect(result.current.projects.map((p) => p.id)).toEqual(["proj-1"]),
    );
  });
});
