import {
  DndContext,
  PointerSensor,
  useSensor,
  useSensors,
  type Announcements,
  type CollisionDetection,
  type DragEndEvent,
} from "@dnd-kit/core";
import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Star } from "lucide-react";

import { AccountShell } from "./account/AccountShell";
import { ErrorState } from "@/components/StateMessage";
import { Button } from "@/components/ui/button";
import { FocusableButton } from "@/components/ui/focusable-button";
import { Checkbox } from "@/components/ui/checkbox";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { BulkTagActions } from "@/components/favorites/BulkTagActions";
import { FavoriteRow } from "@/components/favorites/FavoriteRow";
import { returnNotesOfRemoved } from "@/components/favorites/use-note-draft";
import { useSavedReturn } from "@/components/favorites/use-saved-return";
import { FilterBar } from "@/components/favorites/FilterBar";
import { ProjectSidebar } from "@/components/favorites/ProjectSidebar";
import { TagsManager } from "@/components/favorites/TagsManager";
import {
  FAVORITES_BATCH_LIMIT,
  batchStaleTime,
  fetchAgreementMetadataBatch,
  fetchSectionDetailsBatch,
} from "@/components/favorites/api";
import { refreshSavedIfGone } from "@/components/favorites/refresh-saved";
import { belongsToProject, filterFavorites, hasActiveFilters, isFilter } from "@/components/favorites/helpers";
import {
  EMPTY_FILTERS,
  type AgreementMetadata,
  type FavoriteFilters,
  type Filter,
  type SectionDetails,
} from "@/components/favorites/types";
import { useToast } from "@/hooks/use-toast";
import { errorMessage } from "@/lib/api/client";
import { useAuth } from "@/hooks/use-auth";
import { useFavorites } from "@/contexts/FavoritesContext";
import {
  bulkCopyFavorites as apiBulkCopyFavorites,
  bulkMoveFavorites as apiBulkMoveFavorites,
  bulkUpdateFavoriteTags as apiBulkUpdateFavoriteTags,
  listFavorites,
  type Favorite,
  type FavoriteProject,
  type FavoriteTag,
} from "@/lib/favorites-api";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { returnFocusTo } from "@/lib/restore-focus";
import { updateFavoriteList } from "@/lib/update-favorite-list";
import { keys } from "@/lib/query-keys";

/**
 * The project that shows under the pointer, behind the dragged row. The rules of
 * dnd-kit compare boxes: they prefer a taller project, and they also find one
 * that is scrolled out of the list.
 */
const projectUnderPointer: CollisionDetection = ({ droppableContainers, pointerCoordinates }) => {
  if (!pointerCoordinates) return [];
  const top = document
    .elementsFromPoint(pointerCoordinates.x, pointerCoordinates.y)
    .find((element) => !element.closest("[data-saved-row]"));
  return droppableContainers.filter(({ node }) => top && node.current?.contains(top)).map(({ id }) => ({ id }));
};

const EMPTY_AGREEMENTS: Partial<Record<string, AgreementMetadata | null>> = {};
const EMPTY_SECTIONS: Partial<Record<string, SectionDetails | null>> = {};
const EMPTY_FAVORITES: Favorite[] = [];
// Dragging is for a pointer only, and the default messages read out internal ids.
// "Move to project" does the same job, and a toast reports each move.
const NO_ANNOUNCEMENTS: Announcements = {
  onDragStart: () => undefined,
  onDragOver: () => undefined,
  onDragEnd: () => undefined,
  onDragCancel: () => undefined,
};
// The bulk bar goes away with the selection.
const toCurrentTab = returnFocusTo(() => document.querySelector<HTMLElement>('[role="tab"][aria-selected="true"]'));

export default function FavoritesPage() {
  const { user } = useAuth();
  return <AccountFavorites key={user?.id} />;
}

function AccountFavorites() {
  const { status, user } = useAuth();
  const { toast } = useToast();
  const {
    projects,
    ensureProjectsLoaded,
    setFavoriteTagsCache,
    savedReturns,
    noteDrafts,
    tags,
    tagCatalog,
  } = useFavorites();
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  // A choice counts only while its project exists: another device can remove it.
  const [moveChoice, setBulkProjectId] = useState("");
  const [copyChoice, setBulkCopyProjectId] = useState("");
  const existing = (id: string) => projects.some((project) => project.id === id) ? id : "";
  const bulkProjectId = existing(moveChoice);
  const bulkCopyProjectId = existing(copyChoice);
  const [bulkPending, setBulkPending] = useState(false);
  // Account changes remount this page. Never send the next batch as another user.
  const mounted = useRef(false);
  useLayoutEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  const sensors = useSensors(
    useSensor(PointerSensor, { activationConstraint: { distance: 8 } }),
  );

  const signedIn = status === "authenticated" && !!user;
  useEffect(() => {
    if (signedIn) ensureProjectsLoaded();
  }, [signedIn, ensureProjectsLoaded]);

  const queryClient = useQueryClient();
  const userId = user?.id ?? null;
  const listKey = useMemo(() => keys.favorites.list(userId), [userId]);
  const favoritesQuery = useQuery({
    queryKey: listKey,
    queryFn: async ({ signal }) => {
      const rows = await listFavorites();
      // A canceled refresh must not overwrite tags in the shared star cache.
      signal.throwIfAborted();
      returnNotesOfRemoved(noteDrafts, queryClient.getQueryData(listKey), rows);
      const normalized = rows.map((row) => ({
        ...row,
        project_ids: row.project_ids.length > 0 ? row.project_ids : [row.project_id],
      }));
      for (const fav of normalized) {
        setFavoriteTagsCache(fav.id, fav.tags);
      }
      return normalized;
    },
    enabled: signedIn && !IS_SERVER_RENDER,
    // Refresh on visits and reconnects. Drop the list when the page closes.
    staleTime: 0,
    gcTime: 0,
    retry: false,
    refetchOnWindowFocus: false,
  });
  const favorites = favoritesQuery.data ?? EMPTY_FAVORITES;
  const loading = favoritesQuery.isPending;
  const setFavorites = useCallback(
    (update: (prev: Favorite[]) => Favorite[]) =>
      updateFavoriteList(queryClient, listKey, update),
    [queryClient, listKey],
  );

  // One batched request for agreement metadata (filtering + richer display)
  // instead of one request per favorite.
  const agreementUuids = useMemo(() => {
    const unique = new Set<string>();
    for (const fav of favorites) {
      if (fav.agreement_uuid) unique.add(fav.agreement_uuid);
    }
    return Array.from(unique).sort();
  }, [favorites]);
  const agreementQuery = useQuery({
    queryKey: keys.favorites.agreementMetadata(agreementUuids),
    queryFn: () => fetchAgreementMetadataBatch(agreementUuids),
    // Removing one favorite changes the query key. Keep the other rows
    // visible and selected while their deal details refresh.
    placeholderData: keepPreviousData,
    enabled:
      status === "authenticated" && !!user && agreementUuids.length > 0,
    staleTime: batchStaleTime(agreementUuids),
  });
  const agreementByUuid = agreementQuery.data ?? EMPTY_AGREEMENTS;

  // Same batching for section details: one request per 500 section favorites.
  // While the query is in flight, lookups are undefined (= loading). After it
  // settles, a row without details shows "Details unavailable".
  const sectionUuids = useMemo(() => {
    const unique = new Set<string>();
    for (const fav of favorites) {
      if (fav.item_type === "section") unique.add(fav.item_uuid);
    }
    return Array.from(unique).sort();
  }, [favorites]);
  const sectionQuery = useQuery({
    queryKey: keys.favorites.sectionDetails(sectionUuids),
    queryFn: () => fetchSectionDetailsBatch(sectionUuids),
    placeholderData: keepPreviousData,
    enabled: status === "authenticated" && !!user && sectionUuids.length > 0,
    staleTime: batchStaleTime(sectionUuids),
  });

  const sectionByUuid = sectionQuery.data ?? EMPTY_SECTIONS;
  const sectionsSettled = sectionQuery.isSuccess && !sectionQuery.isPlaceholderData;

  const { initial, remember, container } = useSavedReturn(
    savedReturns.favorites, favoritesQuery.isSuccess && !agreementQuery.isLoading && !sectionQuery.isLoading,
  );
  const [filter, setFilter] = useState<Filter>(initial?.filter ?? "all");
  const [openProjectId, setActiveProjectId] = useState<string | null>(initial?.activeProjectId ?? null);
  const activeProjectId = openProjectId && projects.length > 0 ? existing(openProjectId) || null : openProjectId;
  const [chosenFilters, setFilters] = useState<FavoriteFilters>(initial?.filters ?? EMPTY_FILTERS);
  // The filter panel does not list a tag that another device removed, so nobody could clear it.
  const filters = useMemo(() => tagCatalog.status !== "success" ? chosenFilters : {
    ...chosenFilters,
    tagIds: chosenFilters.tagIds.filter((id) => tags.some((tag) => tag.id === id)),
  }, [chosenFilters, tagCatalog.status, tags]);
  // A deal that is no longer available (null) is settled: a retry cannot find it.
  const incompleteFilter = hasActiveFilters({ ...filters, tagIds: [] })
    && agreementUuids.some(id => agreementByUuid[id] === undefined);

  const counts = useMemo(() => {
    const c: Record<Filter, number> = {
      all: favorites.length,
      section: 0,
      excerpt: 0,
      agreement: 0,
      tax_clause: 0,
    };
    for (const fav of favorites) c[fav.item_type] += 1;
    return c;
  }, [favorites]);

  const projectCounts = useMemo(() => {
    const next: Record<string, number> = {};
    for (const fav of favorites) {
      const projectIds =
        fav.project_ids.length > 0 ? fav.project_ids : [fav.project_id];
      for (const projectId of projectIds) {
        next[projectId] = (next[projectId] ?? 0) + 1;
      }
    }
    return next;
  }, [favorites]);

  const visible = useMemo(
    () => filterFavorites(favorites, { activeProjectId, filter, filters, agreementByUuid }),
    [activeProjectId, filter, filters, favorites, agreementByUuid],
  );

  // Drop selected favorites that a filter change hid (adjusting state while
  // rendering, instead of in an effect).
  const [selectionVisible, setSelectionVisible] = useState(visible);
  if (!loading && selectionVisible !== visible) {
    setSelectionVisible(visible);
    if (selectedIds.size > 0) {
      const visibleIds = new Set(visible.map((fav) => fav.id));
      const next = new Set(Array.from(selectedIds).filter((id) => visibleIds.has(id)));
      if (next.size !== selectedIds.size) setSelectedIds(next);
    }
  }

  if (status === "loading" || !user) {
    return (
      <AccountShell title="Favorites">
        <div className="text-sm text-muted-foreground">Loading…</div>
      </AccountShell>
    );
  }
  const loadError = favoritesQuery.isError && (
    <ErrorState
      variant="inline"
      title={favoritesQuery.isRefetchError ? "Couldn't refresh favorites" : "Couldn't load favorites"}
      error={favoritesQuery.error}
      onRetry={() => void favoritesQuery.refetch()}
    />
  );
  if (favoritesQuery.isLoadingError) {
    return <AccountShell title="Favorites">{loadError}</AccountShell>;
  }

  const handleTagUpdated = (tag: FavoriteTag) => {
    setFavorites((prev) =>
      prev.map((f) => ({
        ...f,
        tags: f.tags.map((existing) =>
          existing.id === tag.id ? tag : existing,
        ),
      })),
    );
  };
  const handleTagDeleted = (tagId: string) => {
    setFilters((prev) => ({
      ...prev,
      tagIds: prev.tagIds.filter((id) => id !== tagId),
    }));
    setFavorites((prev) =>
      prev.map((f) => ({
        ...f,
        tags: f.tags.filter((tag) => tag.id !== tagId),
      })),
    );
  };
  const handleSelectFavorite = (id: string, selected: boolean) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (selected) {
        next.add(id);
      } else {
        next.delete(id);
      }
      return next;
    });
  };
  const visibleIds = visible.map((fav) => fav.id);
  const selectedVisibleCount = visibleIds.filter((id) =>
    selectedIds.has(id),
  ).length;
  const allVisibleSelected =
    visibleIds.length > 0 && selectedVisibleCount === visibleIds.length;
  const someVisibleSelected =
    selectedVisibleCount > 0 && selectedVisibleCount < visibleIds.length;
  const handleToggleVisibleSelection = (selected: boolean) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      for (const id of visibleIds) {
        if (selected) {
          next.add(id);
        } else {
          next.delete(id);
        }
      }
      return next;
    });
  };
  const runBulk = async <T,>(
    ids: string[],
    failure: string,
    send: (batch: string[]) => Promise<T>,
    apply: (result: T) => void,
    keepSelection = false,
  ) => {
    if (bulkPending || ids.length === 0) return false;
    setBulkPending(true);
    let completed = 0;
    try {
      while (completed < ids.length) {
        const batch = ids.slice(completed, completed + FAVORITES_BATCH_LIMIT);
        const result = await send(batch);
        // The same account may have reopened Favorites during this batch.
        apply(result);
        completed += batch.length;
        if (!mounted.current) return false;
      }
      return true;
    } catch (error) {
      refreshSavedIfGone(queryClient, error);
      if (mounted.current) {
        const reason = errorMessage(error, "Please try again.");
        toast({
          title: failure,
          description: completed
            ? `${reason} Updated ${completed} of ${ids.length} favorites. Retry the remaining selection.`
            : reason,
          variant: "destructive",
        });
      }
      return false;
    } finally {
      // A session check can hide this page without unmounting it. Finish
      // local bookkeeping even when the next batch must not be sent.
      if (completed && (!keepSelection || completed < ids.length)) {
        setSelectedIds((prev) => {
          const next = new Set(prev);
          for (const id of ids.slice(0, completed)) next.delete(id);
          return next;
        });
      }
      setBulkPending(false);
    }
  };
  const handleProjectAction = async (
    action: "move" | "copy",
    favoriteIds: string[],
    projectId: string,
  ) => {
    if (!projectId) return;
    const move = action === "move";
    const success = await runBulk(
      favoriteIds,
      `Couldn't ${action} favorites`,
      async (batch) => move
        ? await apiBulkMoveFavorites(batch, projectId)
        : await apiBulkCopyFavorites(batch, [projectId]),
      (result) => {
        const changed = new Set(result.favorite_ids);
        setFavorites((prev) =>
          prev.map((fav) => {
            if (!changed.has(fav.id)) return fav;
            return move
              ? { ...fav, project_id: projectId, project_ids: [projectId] }
              : { ...fav, project_ids: [...new Set([...fav.project_ids, projectId])] };
          }),
        );
      },
    );
    if (!success) return;
    if (move) setBulkProjectId("");
    else setBulkCopyProjectId("");
    const name = projects.find((project) => project.id === projectId)?.name ?? "project";
    toast({ title: `${move ? "Moved" : "Copied"} ${favoriteIds.length} to ${name}` });
  };
  const handleBulkUpdateTags = async (
    tagIds: string[],
    action: "add" | "remove",
  ) => {
    if (selectedIds.size === 0 || tagIds.length === 0) return;
    const applyTags = ({ tags_by_favorite }: Awaited<ReturnType<typeof apiBulkUpdateFavoriteTags>>) => {
      for (const [id, tags] of Object.entries(tags_by_favorite)) setFavoriteTagsCache(id, tags);
      setFavorites((prev) =>
        prev.map((fav) => {
          const tags = tags_by_favorite[fav.id];
          return tags ? { ...fav, tags } : fav;
        }),
      );
    };
    const success = await runBulk(
      Array.from(selectedIds),
      "Couldn't update tags",
      (batch) => apiBulkUpdateFavoriteTags(batch, tagIds, action, applyTags),
      applyTags,
      true,
    );
    if (!success) throw new Error("bulk tag update failed");
    toast({
      title: action === "add"
        ? "Tags applied to selected favorites"
        : "Tags removed from selected favorites",
    });
  };
  const handleDragEnd = (event: DragEndEvent) => {
    const favoriteId = event.active.data.current?.favoriteId;
    const projectId = event.over?.data.current?.projectId;
    if (typeof favoriteId !== "string" || typeof projectId !== "string") return;
    const fav = favorites.find((row) => row.id === favoriteId);
    // A move replaces all memberships, even when the destination already has a copy.
    if (!fav || belongsToProject(fav, projectId)) return;
    void handleProjectAction("move", [favoriteId], projectId);
  };
  const handleProjectCreated = (project: FavoriteProject) => {
    setActiveProjectId(project.id);
  };
  const handleProjectDeleted = (
    projectId: string,
    reassignProjectId: string,
  ) => {
    setFavorites((prev) =>
      prev.map((fav) =>
        belongsToProject(fav, projectId)
          ? {
              ...fav,
              project_id:
                fav.project_id === projectId
                  ? reassignProjectId
                  : fav.project_id,
              project_ids: Array.from(
                new Set(
                  fav.project_ids
                    .filter((id) => id !== projectId)
                    .concat(reassignProjectId),
                ),
              ),
            }
          : fav,
      ),
    );
    if (activeProjectId === projectId) {
      setActiveProjectId(reassignProjectId);
    }
  };

  return (
    <DndContext sensors={sensors} collisionDetection={projectUnderPointer} onDragEnd={handleDragEnd} accessibility={{ announcements: NO_ANNOUNCEMENTS }}>
      <AccountShell
        title="Favorites"
        actions={
          <span className="text-sm font-medium tabular-nums text-muted-foreground">
            {incompleteFilter ? "Incomplete results" : `${visible.length} of ${favorites.length} shown`}
          </span>
        }
        projects={
          <ProjectSidebar
            projects={projects}
            activeProjectId={activeProjectId}
            projectCounts={projectCounts}
            total={counts.all}
            onSelectProject={setActiveProjectId}
            onProjectCreated={handleProjectCreated}
            onProjectDeleted={handleProjectDeleted}
          />
        }
      >
        <div className="w-full min-w-0">
          {loadError}
          <div className="border-y border-border">
            <div className="grid min-w-0 grid-cols-1 divide-y divide-border sm:grid-cols-2 sm:divide-x sm:divide-y-0">
              <TagsManager
                onTagUpdated={handleTagUpdated}
                onTagDeleted={handleTagDeleted}
              />
              <FilterBar
                filters={filters}
                onChange={setFilters}
                onClear={() => setFilters(EMPTY_FILTERS)}
              />
            </div>
          </div>

          <div>
            <div className="min-w-0 space-y-4 pt-4">
              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div className="flex min-w-0 flex-col gap-3 xl:flex-row xl:items-center">
                  <h2 className="shrink-0 text-base font-semibold tracking-tight text-foreground">
                    Saved items
                  </h2>
                  <Tabs
                    value={filter}
                    onValueChange={(value) => {
                      if (isFilter(value)) setFilter(value);
                    }}
                    className="min-w-0"
                  >
                    <div className="max-w-full overflow-x-auto">
                      {/* aria-controls overrides Radix's generated content ids:
                          all tabs filter the one shared items panel. */}
                      <TabsList className="min-h-9 flex-wrap tabular-nums">
                        <TabsTrigger
                          className="px-3 text-sm"
                          value="all"
                          aria-controls="favorites-items-panel"
                        >
                          All ({counts.all})
                        </TabsTrigger>
                        <TabsTrigger
                          className="px-3 text-sm"
                          value="section"
                          aria-controls="favorites-items-panel"
                        >
                          Sections ({counts.section})
                        </TabsTrigger>
                        <TabsTrigger
                          className="px-3 text-sm"
                          value="excerpt"
                          aria-controls="favorites-items-panel"
                        >
                          Excerpts ({counts.excerpt})
                        </TabsTrigger>
                        <TabsTrigger
                          className="px-3 text-sm"
                          value="agreement"
                          aria-controls="favorites-items-panel"
                        >
                          Deals ({counts.agreement})
                        </TabsTrigger>
                        <TabsTrigger
                          className="px-3 text-sm"
                          value="tax_clause"
                          aria-controls="favorites-items-panel"
                        >
                          Tax clauses ({counts.tax_clause})
                        </TabsTrigger>
                      </TabsList>
                    </div>
                  </Tabs>
                </div>
                <label className="flex min-h-9 shrink-0 cursor-pointer items-center gap-2 text-sm font-medium text-foreground">
                  <Checkbox
                    checked={
                      allVisibleSelected
                        ? true
                        : someVisibleSelected
                          ? "indeterminate"
                          : false
                    }
                    onCheckedChange={(checked) =>
                      handleToggleVisibleSelection(checked === true)
                    }
                    disabled={bulkPending || visibleIds.length === 0}
                    aria-label={
                      allVisibleSelected
                        ? "Deselect all visible favorites"
                        : "Select all visible favorites"
                    }
                  />
                  <span>
                    {allVisibleSelected ? "Deselect all" : "Select all"}
                  </span>
                </label>
              </div>

              {selectedIds.size > 0 ? (
                <div ref={toCurrentTab} className="sticky top-16 z-20 [@media(height<32rem)]:static flex flex-col gap-2 border-y border-border bg-background py-3 sm:flex-row sm:items-center">
                  <span className="shrink-0 text-sm font-medium tabular-nums text-vermilion">
                    {selectedIds.size} selected
                  </span>
                  <div className="grid min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-2 sm:flex sm:flex-wrap">
                    <Select
                      disabled={bulkPending || projects.length === 0}
                      value={bulkProjectId}
                      onValueChange={setBulkProjectId}
                    >
                      <SelectTrigger
                        className="h-11 w-full text-sm sm:h-8 sm:w-44"
                        aria-label="Move selected favorites to project"
                      >
                        <SelectValue placeholder="Move to project" />
                      </SelectTrigger>
                      <SelectContent>
                        {projects.map((project) => (
                          <SelectItem key={project.id} value={project.id}>
                            {project.name}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                    <FocusableButton
                      type="button"
                      size="sm"
                      className="h-11 sm:h-8"
                      inactive={bulkPending || !bulkProjectId}
                      onClick={() =>
                        void handleProjectAction(
                          "move",
                          Array.from(selectedIds),
                          bulkProjectId,
                        )
                      }
                    >
                      Move
                    </FocusableButton>
                    <Select
                      disabled={bulkPending || projects.length === 0}
                      value={bulkCopyProjectId}
                      onValueChange={setBulkCopyProjectId}
                    >
                      <SelectTrigger
                        className="h-11 w-full text-sm sm:h-8 sm:w-44"
                        aria-label="Copy selected favorites to project"
                      >
                        <SelectValue placeholder="Copy to project" />
                      </SelectTrigger>
                      <SelectContent>
                        {projects.map((project) => (
                          <SelectItem key={project.id} value={project.id}>
                            {project.name}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                    <FocusableButton
                      type="button"
                      size="sm"
                      variant="outline"
                      className="h-11 sm:h-8"
                      inactive={bulkPending || !bulkCopyProjectId}
                      onClick={() =>
                        void handleProjectAction(
                          "copy",
                          Array.from(selectedIds),
                          bulkCopyProjectId,
                        )
                      }
                    >
                      Copy
                    </FocusableButton>
                    <BulkTagActions
                      disabled={bulkPending}
                      onSubmit={handleBulkUpdateTags}
                    />
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      className="h-11 sm:h-8"
                      disabled={bulkPending}
                      onClick={() => setSelectedIds(new Set())}
                    >
                      Clear
                    </Button>
                  </div>
                </div>
              ) : null}

              {/* Shared panel for all four filter tabs; the triggers point
                  their aria-controls here (there are no per-tab panels). */}
              <div
                ref={container}
                onClickCapture={event => remember(event, { filter, activeProjectId, filters })}
                id="favorites-items-panel"
                role="tabpanel"
                aria-label="Saved items"
              >
              {incompleteFilter && (
                <div role="status" className="flex flex-wrap items-center gap-2 py-3 text-sm text-muted-foreground">
                  {agreementQuery.isFetching ? "Loading deal details…" : (
                    <>
                      Some deal details are unavailable. Filters may omit matching favorites.
                      <Button type="button" variant="outline" size="sm" onClick={() => void agreementQuery.refetch()}>
                        Retry deal details
                      </Button>
                    </>
                  )}
                </div>
              )}
              {loading ? (
                <div className="space-y-2" aria-label="Loading favorites">
                  {Array.from({ length: 4 }, (_, index) => (
                    <Skeleton key={index} className="h-28 w-full rounded-lg" />
                  ))}
                </div>
              ) : visible.length === 0 && incompleteFilter ? null : visible.length === 0 ? (
                <div className="flex flex-col items-center gap-2 border-t border-border px-4 py-12 text-center">
                  <Star className="h-6 w-6 text-muted-foreground" />
                  <div className="text-sm font-medium">
                    {favorites.length === 0
                      ? "No favorites yet"
                      : "No favorites match these filters"}
                  </div>
                  <div className="text-sm text-muted-foreground">
                    {favorites.length === 0
                      ? "Star a search result or agreement, or select text in an agreement to save an excerpt."
                      : "Try clearing some filters."}
                  </div>
                </div>
              ) : (
                <div className="divide-y divide-border border-y border-border">
                  {visible.map((fav) => (
                    <FavoriteRow
                      key={fav.id}
                      userId={user.id}
                      fav={fav}
                      agreement={
                        fav.agreement_uuid
                          ? agreementByUuid[fav.agreement_uuid]
                          : undefined
                      }
                      sectionDetails={
                        fav.item_type === "section"
                          ? sectionByUuid[fav.item_uuid] ?? (sectionsSettled ? null : undefined)
                          : null
                      }
                      selected={selectedIds.has(fav.id)}
                      onSelectChange={handleSelectFavorite}
                      onTagsChanged={setFavoriteTagsCache}
                      onTagDeleted={handleTagDeleted}
                    />
                  ))}
                </div>
              )}
              </div>
            </div>
          </div>
        </div>
      </AccountShell>
    </DndContext>
  );
}
