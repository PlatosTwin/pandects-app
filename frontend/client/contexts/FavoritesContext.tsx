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
import type { SavedReturns } from "@/components/favorites/use-saved-return";
import { isApiError } from "@/lib/api/client";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { updateFavoriteList } from "@/lib/update-favorite-list";
import { watchUnsavedText } from "@/lib/unsaved-text";
import { favoriteKeys } from "@/lib/favorites-query-keys";
import {
  bulkUpdateFavoriteTags,
  createProject as apiCreateProject,
  createTag as apiCreateTag,
  deleteFavorite as apiDeleteFavorite,
  deleteProject as apiDeleteProject,
  deleteTag as apiDeleteTag,
  favoritesExists,
  listFavoriteProjects as apiListFavoriteProjects,
  listTags as apiListTags,
  patchProject as apiPatchProject,
  patchTag as apiPatchTag,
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
  /** For a passage that is not saved yet: the id that every try to save it uses. */
  itemUuid?: string;
  /** The saved note this text started from. The server refuses the save when it has changed. */
  base: string | null;
  /** The note of the last failed save. It may have arrived although its answer did not. */
  sent?: string | null;
  /**
   * "conflict": another save came first. `base` is then the note saved now.
   * "removed": the favorite no longer exists, so no save can work.
   */
  status: "editing" | "saving" | "failed" | "conflict" | "removed";
  /** Why the server refused the last save. */
  message?: string;
}

export interface NoteDraftStore {
  items: Map<string, NoteDraft>;
  listeners: Set<() => void>;
  /** Set while the session is checked, and for good once another account replaces this one. */
  paused?: boolean;
  /** Runs once another account, or a sign-out, replaces this account. */
  onEnd?: () => void;
}

const EMPTY_TAGS: FavoriteTag[] = [];
const EMPTY_PROJECTS: FavoriteProject[] = [];

// Query results change identity on every render. Share only the state the
// catalog controls need so unrelated renders don't update every star.
function useCatalogState({ status, fetchStatus, refetch }: UseQueryResult) {
  return useMemo(() => ({ status, fetchStatus, refetch }), [status, fetchStatus, refetch]);
}

interface FavoritesContextValue {
  savedReturns: SavedReturns;
  noteDrafts: NoteDraftStore;
  isStarred: (itemType: FavoriteItemType, itemUuid: string) => boolean;
  favoriteIdFor: (
    itemType: FavoriteItemType,
    itemUuid: string,
  ) => string | null | undefined;
  /** Records an item as starred, or with null as not starred. */
  setStar: (itemType: FavoriteItemType, itemUuid: string, favoriteId: string | null) => void;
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
  setFavoriteTagsCache: (favoriteId: string, tags: FavoriteTag[]) => void;
  updateFavoriteTags: (
    favoriteId: string,
    tagIds: string[],
    action: "add" | "remove",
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
    savedReturns: { favorites: new Map(), excerpts: new Map() },
    noteDrafts: { items: new Map(), listeners: new Set() } as NoteDraftStore,
    pending: new Map<FavoriteItemType, string[]>(),
    section: new Set<string>(),
    excerpt: new Set<string>(),
    agreement: new Set<string>(),
    tax_clause: new Set<string>(),
  }), [userId]);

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
    setTagsEnabled(false);
    setProjectsEnabled(false);
  }
  // A session check pauses new actions, but completed saves and rollbacks
  // still belong to this account until another account replaces it.
  const owner = useRef(requests);
  useLayoutEffect(() => {
    if (owner.current !== requests) owner.current.noteDrafts.onEnd?.();
    owner.current = requests;
    owner.current.noteDrafts.paused = false;
    return () => { owner.current.noteDrafts.paused = true; };
  }, [requests]);
  // A draft that only repeats the saved note is an editor that was opened, not text to keep.
  useEffect(() => watchUnsavedText(() => [...requests.noteDrafts.items.values()].some(
    ({ text, base }) => Boolean(text.trim()) && text.trim() !== (base ?? ""),
  )), [requests]);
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
        // An interrupted lookup cannot populate the cache. Release its IDs
        // so the star effects can request them when this account resumes.
        const release = () => batch.forEach((uuid) => requested.delete(uuid));
        if (requests.noteDrafts.paused) return release();
        try {
          const map = await favoritesExists(itemType, batch);
          if (requests.noteDrafts.paused) return release();
          // A newer edit or deletion takes precedence over a pending read.
          const found = Object.fromEntries(batch.map((uuid) => [uuid, map[uuid] ?? null]));
          setByType((prev) => ({
            ...prev,
            [itemType]: { ...found, ...prev[itemType] },
          }));
        } catch {
          release();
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

  const setFavoriteTagsCache = useCallback(
    (favoriteId: string, tags: FavoriteTag[]) => {
      if (owner.current !== requests) return;
      const queryKey = [...favoriteKeys.swatches(userId), favoriteId];
      // A detail read or edit supersedes any earlier swatch request.
      const state = queryClient.getQueryState(queryKey);
      if (state && state.fetchStatus !== "idle") void queryClient.cancelQueries({ queryKey });
      queryClient.setQueryData(queryKey, tags);
    },
    [queryClient, requests, userId],
  );

  const setStar = useCallback(
    (itemType: FavoriteItemType, itemUuid: string, favoriteId: string | null) => {
      if (owner.current !== requests) return;
      setByType((prev) => ({
        ...prev,
        [itemType]: { ...prev[itemType], [itemUuid]: favoriteId },
      }));
    },
    [requests],
  );

  const cacheFavorite = useCallback(
    (favorite: Favorite) => {
      setStar(favorite.item_type, favorite.item_uuid, favorite.id);
      setFavoriteTagsCache(favorite.id, favorite.tags);
    },
    [setStar, setFavoriteTagsCache],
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
      setStar(itemType, itemUuid, null);
      try {
        await apiDeleteFavorite(favoriteId);
      } catch (error) {
        // A second tab may have deleted the same favorite first.
        if (!isApiError(error) || error.status !== 404) {
          setStar(itemType, itemUuid, favoriteId);
          throw error;
        }
      }
      queryClient.removeQueries({ queryKey: [...favoriteKeys.swatches(userId), favoriteId] });
    },
    [queryClient, setStar, userId],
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

  const updateCachedTags = useCallback((update: (tags: FavoriteTag[]) => FavoriteTag[]) => {
    if (owner.current !== requests) return;
    updateFavoriteList<FavoriteTag>(queryClient, favoriteKeys.tags(userId), (tags) => sortTags(update(tags)));
    const queryKey = favoriteKeys.swatches(userId);
    void queryClient.cancelQueries({ queryKey });
    queryClient.setQueriesData<FavoriteTag[]>({ queryKey }, (tags) => tags && update(tags));
    // Restart only the initial reads that could still include the old tag.
    void queryClient.invalidateQueries({ queryKey, predicate: (query) => !query.state.data });
  }, [queryClient, userId, requests]);

  const updateTag = useCallback(
    async (id: string, patch: { name?: string; color?: TagColor }) => {
      const updated = await apiPatchTag(id, patch);
      updateCachedTags((list) => list.map((tag) => tag.id === updated.id ? updated : tag));
      return updated;
    },
    [updateCachedTags],
  );

  const removeTag = useCallback(
    async (id: string) => {
      await apiDeleteTag(id);
      updateCachedTags((list) => list.filter((tag) => tag.id !== id));
    },
    [updateCachedTags],
  );

  // --- Per-favorite tags ---
  const updateFavoriteTags = useCallback(
    async (favoriteId: string, tagIds: string[], action: "add" | "remove") => {
      // An empty list means the edit succeeded and no tags remain.
      if (requests.noteDrafts.paused) throw new Error("Session changed");
      const apply = ({ tags_by_favorite }: Awaited<ReturnType<typeof bulkUpdateFavoriteTags>>) => {
        const fresh = tags_by_favorite[favoriteId];
        setFavoriteTagsCache(favoriteId, fresh);
        refreshList();
        return fresh;
      };
      return apply(await bulkUpdateFavoriteTags([favoriteId], tagIds, action, apply));
    },
    [setFavoriteTagsCache, refreshList, requests],
  );

  const value = useMemo<FavoritesContextValue>(
    () => ({
      savedReturns: requests.savedReturns,
      noteDrafts: requests.noteDrafts,
      isStarred,
      favoriteIdFor,
      setStar,
      cacheFavorite,
      ensureLoaded,
      upsertFavorite,
      deleteFavorite,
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
      setFavoriteTagsCache,
      updateFavoriteTags,
    }),
    [
      requests,
      isStarred,
      favoriteIdFor,
      setStar,
      cacheFavorite,
      ensureLoaded,
      upsertFavorite,
      deleteFavorite,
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
      setFavoriteTagsCache,
      updateFavoriteTags,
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
