import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { useQuery, useQueryClient, type QueryKey, type UseQueryResult } from "@tanstack/react-query";
import { useAuth } from "@/hooks/use-auth";
import { isApiError } from "@/lib/api/client";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { updateFavoriteList } from "@/lib/update-favorite-list";
import { favoriteKeys } from "@/lib/favorites-query-keys";
import {
  createProject as apiCreateProject,
  createTag as apiCreateTag,
  deleteFavorite as apiDeleteFavorite,
  deleteProject as apiDeleteProject,
  deleteTag as apiDeleteTag,
  favoritesExists,
  getFavoriteTags as apiGetFavoriteTags,
  listFavoriteProjects as apiListFavoriteProjects,
  listTags as apiListTags,
  patchFavorite as apiPatchFavorite,
  patchProject as apiPatchProject,
  patchTag as apiPatchTag,
  setFavoriteTags as apiSetFavoriteTags,
  upsertFavorite as apiUpsertFavorite,
  type Favorite,
  type FavoriteProject,
  type FavoriteCreateInput,
  type FavoriteItemType,
  type FavoriteTag,
  type TagColor,
} from "@/lib/favorites-api";

// Undefined until a lookup succeeds. Null means the item is not starred.
type StarMap = Partial<Record<string, string | null>>;

export interface NoteDraft {
  text: string;
  editor: string;
  status: "editing" | "saving" | "failed";
}

const EMPTY_TAGS: FavoriteTag[] = [];
const EMPTY_PROJECTS: FavoriteProject[] = [];

// Query results change identity on every render. Share only the state the
// catalog controls need so unrelated renders don't update every star.
function useCatalogState({ status, fetchStatus, refetch }: UseQueryResult) {
  return useMemo(() => ({ status, fetchStatus, refetch }), [status, fetchStatus, refetch]);
}

interface FavoritesContextValue {
  noteDrafts: { items: Map<string, NoteDraft>; listeners: Set<() => void> };
  isStarred: (itemType: FavoriteItemType, itemUuid: string) => boolean;
  favoriteIdFor: (
    itemType: FavoriteItemType,
    itemUuid: string,
  ) => string | null | undefined;
  cacheFavorite: (favorite: Favorite) => void;
  ensureLoaded: (itemType: FavoriteItemType, itemUuids: string[]) => void;
  upsertFavorite: (
    input: FavoriteCreateInput,
  ) => Promise<Favorite & { created: boolean }>;
  deleteFavorite: (
    itemType: FavoriteItemType,
    itemUuid: string,
    favoriteId: string,
  ) => Promise<void>;
  patchFavorite: (
    favoriteId: string,
    patch: { note?: string | null; project_id?: string | null },
  ) => Promise<void>;
  // Project catalog
  projects: FavoriteProject[];
  projectCatalog: ReturnType<typeof useCatalogState>;
  ensureProjectsLoaded: () => void;
  createProject: (name: string, color: TagColor) => Promise<FavoriteProject>;
  updateProject: (
    id: string,
    patch: { name?: string; color?: TagColor; sort_order?: number },
  ) => Promise<FavoriteProject>;
  removeProject: (
    id: string,
    reassignProjectId?: string,
  ) => Promise<{ reassigned_to_project_id: string; moved: number }>;
  // Tag catalog
  tags: FavoriteTag[];
  tagCatalog: ReturnType<typeof useCatalogState>;
  ensureTagsLoaded: () => void;
  createTag: (name: string, color: TagColor) => Promise<FavoriteTag>;
  updateTag: (
    id: string,
    patch: { name?: string; color?: TagColor },
  ) => Promise<FavoriteTag>;
  removeTag: (id: string) => Promise<void>;
  // Per-favorite tag cache
  tagsForFavorite: (favoriteId: string) => FavoriteTag[] | undefined;
  loadTagsForFavorite: (favoriteId: string) => Promise<FavoriteTag[]>;
  setFavoriteTagsCache: (favoriteId: string, tags: FavoriteTag[]) => void;
  setFavoriteTags: (
    favoriteId: string,
    tagIds: string[],
  ) => Promise<FavoriteTag[]>;
}

const FavoritesContext = createContext<FavoritesContextValue | null>(null);

const sortProjects = (list: FavoriteProject[]) =>
  [...list].sort((a, b) => a.sort_order - b.sort_order);
const sortTags = (list: FavoriteTag[]) =>
  [...list].sort((a, b) => a.name.localeCompare(b.name));

export function FavoritesProvider({ children }: { children: ReactNode }) {
  const { user } = useAuth();
  const userId = user?.id ?? null;
  const queryClient = useQueryClient();

  // Lazy existence map: keyed by (itemType, itemUuid) → favoriteId. The model
  // is "incremental, request-on-demand for a specific uuid set" — not a great
  // fit for one RQ key per uuid, so we keep it as local state and dedupe
  // requested uuids per account.
  const [byType, setByType] = useState<Record<FavoriteItemType, StarMap>>({
    section: {},
    excerpt: {},
    agreement: {},
    tax_clause: {},
  });
  const requests = useMemo(() => ({
    userId,
    noteDrafts: { items: new Map<string, NoteDraft>(), listeners: new Set<() => void>() },
    pending: new Map<FavoriteItemType, string[]>(),
    section: new Set<string>(),
    excerpt: new Set<string>(),
    agreement: new Set<string>(),
    tax_clause: new Set<string>(),
  }), [userId]);

  // Per-favorite tag cache. Same shape rationale as byType.
  const [favoriteTagsMap, setFavoriteTagsMap] = useState<
    Record<string, FavoriteTag[]>
  >({});

  // Lazy-enable gates for catalogs: caller signals interest via
  // ensureTagsLoaded/ensureProjectsLoaded, and useQuery picks up the work.
  const [tagsEnabled, setTagsEnabled] = useState(false);
  const [projectsEnabled, setProjectsEnabled] = useState(false);

  // Reset all state on sign-in/sign-out: state while rendering, the ref and
  // the query cache in an effect.
  const [stateUserId, setStateUserId] = useState<string | null>(userId);
  if (stateUserId !== userId) {
    setStateUserId(userId);
    setByType({ section: {}, excerpt: {}, agreement: {}, tax_clause: {} });
    setFavoriteTagsMap({});
    setTagsEnabled(false);
    setProjectsEnabled(false);
  }
  const activeRequests = useRef<typeof requests | null>(requests);
  useLayoutEffect(() => {
    activeRequests.current = requests;
    return () => { activeRequests.current = null; };
  }, [requests]);
  useEffect(() => {
    // The new account's own queries may already be loading.
    queryClient.removeQueries({
      queryKey: favoriteKeys.all,
      predicate: ({ queryKey }) => queryKey[2] !== requests.userId,
    });
  }, [requests, queryClient]);

  // --- Catalogs via React Query ---
  const tagsQuery = useQuery({
    queryKey: favoriteKeys.tags(userId),
    queryFn: async () => sortTags(await apiListTags()),
    enabled: !!userId && tagsEnabled && !IS_SERVER_RENDER,
    staleTime: 5 * 60 * 1000,
  });
  const tags = tagsQuery.data ?? EMPTY_TAGS;
  const tagCatalog = useCatalogState(tagsQuery);

  const projectsQuery = useQuery({
    queryKey: favoriteKeys.projects(userId),
    queryFn: async () => sortProjects(await apiListFavoriteProjects()),
    enabled: !!userId && projectsEnabled && !IS_SERVER_RENDER,
    staleTime: 5 * 60 * 1000,
  });
  const projects = projectsQuery.data ?? EMPTY_PROJECTS;
  const projectCatalog = useCatalogState(projectsQuery);

  // --- Existence map ---
  const ensureLoaded = useCallback(
    (itemType: FavoriteItemType, itemUuids: string[]) => {
      if (!requests.userId) return;
      const requested = requests[itemType];
      const batch = requests.pending.get(itemType) ?? [];
      for (const uuid of itemUuids) {
        if (!uuid || requested.has(uuid)) continue;
        requested.add(uuid);
        batch.push(uuid);
      }
      if (!batch.length || requests.pending.has(itemType)) return;
      // Collect the page's individual star effects before the API splits the
      // UUIDs into batches that fit its request size limit.
      requests.pending.set(itemType, batch);
      queueMicrotask(async () => {
        requests.pending.delete(itemType);
        if (activeRequests.current !== requests) return;
        try {
          const map = await favoritesExists(itemType, batch);
          if (activeRequests.current !== requests) return;
          // A newer edit or deletion takes precedence over a pending read.
          const found = Object.fromEntries(batch.map((uuid) => [uuid, map[uuid] ?? null]));
          setByType((prev) => ({
            ...prev,
            [itemType]: { ...found, ...prev[itemType] },
          }));
        } catch {
          batch.forEach((uuid) => requested.delete(uuid));
        }
      });
    },
    [requests],
  );

  const isStarred = useCallback(
    (itemType: FavoriteItemType, itemUuid: string) =>
      Boolean(byType[itemType][itemUuid]),
    [byType],
  );

  const favoriteIdFor = useCallback(
    (itemType: FavoriteItemType, itemUuid: string) =>
      byType[itemType][itemUuid],
    [byType],
  );

  const cacheFavorite = useCallback(
    (favorite: Favorite) => {
      if (activeRequests.current !== requests) return;
      setByType((prev) => ({
        ...prev,
        [favorite.item_type]: {
          ...prev[favorite.item_type],
          [favorite.item_uuid]: favorite.id,
        },
      }));
      setFavoriteTagsMap((prev) => ({
        ...prev,
        [favorite.id]: favorite.tags ?? [],
      }));
    },
    [requests],
  );

  // --- Favorite mutations ---
  // The minimal save response cannot populate a full list. If the user
  // opened a list during the write, replace its pre-save request.
  const refreshList = useCallback((queryKey: QueryKey = favoriteKeys.list(userId)) => {
    const list = { queryKey, exact: true, type: "active" as const };
    void queryClient.cancelQueries(list);
    void queryClient.refetchQueries(list);
  }, [queryClient, userId]);

  const upsertFavorite = useCallback(
    async (input: FavoriteCreateInput) => {
      const { favorite, created } = await apiUpsertFavorite(input);
      cacheFavorite(favorite);
      refreshList();
      if (input.item_type === "excerpt") refreshList(favoriteKeys.excerpts(userId));
      return { ...favorite, created };
    },
    [cacheFavorite, refreshList, userId],
  );

  const deleteFavorite = useCallback(
    async (
      itemType: FavoriteItemType,
      itemUuid: string,
      favoriteId: string,
    ) => {
      const previousTags = favoriteTagsMap[favoriteId];
      setByType((prev) => ({
        ...prev,
        [itemType]: { ...prev[itemType], [itemUuid]: null },
      }));
      setFavoriteTagsMap((prev) => {
        const next = { ...prev };
        delete next[favoriteId];
        return next;
      });
      try {
        await apiDeleteFavorite(favoriteId);
      } catch (error) {
        // A second tab may have deleted the same favorite first.
        if (isApiError(error) && error.status === 404) return;
        if (activeRequests.current !== requests) throw error;
        setByType((prev) => ({
          ...prev,
          [itemType]: {
            ...prev[itemType],
            [itemUuid]: favoriteId,
          },
        }));
        if (previousTags) {
          setFavoriteTagsMap((prev) => ({
            ...prev,
            [favoriteId]: previousTags,
          }));
        }
        throw error;
      }
    },
    [favoriteTagsMap, requests],
  );

  const patchFavorite = useCallback(
    async (
      favoriteId: string,
      patch: { note?: string | null; project_id?: string | null },
    ) => {
      await apiPatchFavorite(favoriteId, patch);
      refreshList();
    },
    [refreshList],
  );

  // --- Projects ---
  const ensureProjectsLoaded = useCallback(() => {
    if (!userId) return;
    setProjectsEnabled(true);
  }, [userId]);

  const createProject = useCallback(
    async (name: string, color: TagColor) => {
      const project = await apiCreateProject({ name, color });
      updateFavoriteList<FavoriteProject>(
        queryClient,
        favoriteKeys.projects(userId),
        (prev) => sortProjects([...prev.filter((p) => p.id !== project.id), project]),
      );
      return project;
    },
    [queryClient, userId],
  );

  const updateProject = useCallback(
    async (
      id: string,
      patch: { name?: string; color?: TagColor; sort_order?: number },
    ) => {
      const updated = await apiPatchProject(id, patch);
      updateFavoriteList<FavoriteProject>(
        queryClient,
        favoriteKeys.projects(userId),
        (prev) =>
          sortProjects(
            prev.map((p) => (p.id === updated.id ? updated : p)),
          ),
      );
      return updated;
    },
    [queryClient, userId],
  );

  const removeProject = useCallback(
    async (id: string, reassignProjectId?: string) => {
      const result = await apiDeleteProject(id, reassignProjectId);
      updateFavoriteList<FavoriteProject>(
        queryClient,
        favoriteKeys.projects(userId),
        (prev) => prev.filter((p) => p.id !== id),
      );
      return {
        reassigned_to_project_id: result.reassigned_to_project_id,
        moved: result.moved,
      };
    },
    [queryClient, userId],
  );

  // --- Tags ---
  const ensureTagsLoaded = useCallback(() => {
    if (!userId) return;
    setTagsEnabled(true);
  }, [userId]);

  const createTag = useCallback(
    async (name: string, color: TagColor) => {
      const { tag } = await apiCreateTag({ name, color });
      updateFavoriteList<FavoriteTag>(queryClient, favoriteKeys.tags(userId), (list) => {
        if (list.some((t) => t.id === tag.id)) return list;
        return sortTags([...list, tag]);
      });
      return tag;
    },
    [queryClient, userId],
  );

  const updateTag = useCallback(
    async (id: string, patch: { name?: string; color?: TagColor }) => {
      const updated = await apiPatchTag(id, patch);
      if (activeRequests.current !== requests) return updated;
      updateFavoriteList<FavoriteTag>(queryClient, favoriteKeys.tags(userId), (prev) =>
        sortTags(
          prev.map((t) => (t.id === updated.id ? updated : t)),
        ),
      );
      setFavoriteTagsMap((prev) => {
        const next: Record<string, FavoriteTag[]> = {};
        for (const [favoriteId, favoriteTags] of Object.entries(prev)) {
          next[favoriteId] = favoriteTags.map((tag) =>
            tag.id === updated.id ? updated : tag,
          );
        }
        return next;
      });
      return updated;
    },
    [queryClient, userId, requests],
  );

  const removeTag = useCallback(
    async (id: string) => {
      await apiDeleteTag(id);
      if (activeRequests.current !== requests) return;
      updateFavoriteList<FavoriteTag>(queryClient, favoriteKeys.tags(userId), (prev) =>
        prev.filter((t) => t.id !== id),
      );
      setFavoriteTagsMap((prev) => {
        const next: Record<string, FavoriteTag[]> = {};
        for (const [favId, ts] of Object.entries(prev)) {
          next[favId] = ts.filter((t) => t.id !== id);
        }
        return next;
      });
    },
    [queryClient, userId, requests],
  );

  // --- Per-favorite tags ---
  const tagsForFavorite = useCallback(
    (favoriteId: string) => favoriteTagsMap[favoriteId],
    [favoriteTagsMap],
  );

  const setFavoriteTagsCache = useCallback(
    (favoriteId: string, list: FavoriteTag[]) => {
      if (activeRequests.current !== requests) return;
      setFavoriteTagsMap((prev) => ({ ...prev, [favoriteId]: list }));
    },
    [requests],
  );

  const loadTagsForFavorite = useCallback(async (favoriteId: string) => {
    const fresh = await apiGetFavoriteTags(favoriteId);
    setFavoriteTagsCache(favoriteId, fresh);
    return fresh;
  }, [setFavoriteTagsCache]);

  const setFavoriteTags = useCallback(
    async (favoriteId: string, tagIds: string[]) => {
      const fresh = await apiSetFavoriteTags(favoriteId, tagIds);
      setFavoriteTagsCache(favoriteId, fresh);
      refreshList();
      return fresh;
    },
    [setFavoriteTagsCache, refreshList],
  );

  const value = useMemo<FavoritesContextValue>(
    () => ({
      noteDrafts: requests.noteDrafts,
      isStarred,
      favoriteIdFor,
      cacheFavorite,
      ensureLoaded,
      upsertFavorite,
      deleteFavorite,
      patchFavorite,
      projects,
      projectCatalog,
      ensureProjectsLoaded,
      createProject,
      updateProject,
      removeProject,
      tags,
      tagCatalog,
      ensureTagsLoaded,
      createTag,
      updateTag,
      removeTag,
      tagsForFavorite,
      loadTagsForFavorite,
      setFavoriteTagsCache,
      setFavoriteTags,
    }),
    [
      requests,
      isStarred,
      favoriteIdFor,
      cacheFavorite,
      ensureLoaded,
      upsertFavorite,
      deleteFavorite,
      patchFavorite,
      projects,
      projectCatalog,
      ensureProjectsLoaded,
      createProject,
      updateProject,
      removeProject,
      tags,
      tagCatalog,
      ensureTagsLoaded,
      createTag,
      updateTag,
      removeTag,
      tagsForFavorite,
      loadTagsForFavorite,
      setFavoriteTagsCache,
      setFavoriteTags,
    ],
  );

  return (
    <FavoritesContext.Provider value={value}>
      {children}
    </FavoritesContext.Provider>
  );
}

export function useFavorites(): FavoritesContextValue {
  const ctx = useContext(FavoritesContext);
  if (!ctx) {
    throw new Error("useFavorites must be used within <FavoritesProvider />");
  }
  return ctx;
}
