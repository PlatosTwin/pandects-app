import type { components } from "@shared/api.gen";
import { apiDelete, apiGet, apiPatch, apiPost, apiRequest } from "@/lib/api/client";

// Response types are generated from the backend spec (shared/api.gen.ts).
type Schemas = components["schemas"];

export type FavoriteItemType = Schemas["FavoriteCreate"]["item_type"];

/** Unicode code points, matching the excerpt limit in backend/schemas/favorites.py. */
export const MAX_EXCERPT_LENGTH = 20_000;

export const TAG_COLORS = [
  "slate",
  "red",
  "orange",
  "amber",
  "green",
  "teal",
  "blue",
  "violet",
] as const satisfies readonly Schemas["FavoriteTag"]["color"][];
export type TagColor = (typeof TAG_COLORS)[number];

/** A tag as attached to a favorite; `created_at` only comes with `GET /v1/me/tags`. */
export type FavoriteTag = Schemas["FavoriteTagRef"] &
  Partial<Pick<Schemas["FavoriteTag"], "created_at">>;

export type Favorite = Schemas["Favorite"];

export type FavoriteProject = Schemas["FavoriteProject"];

export type FavoritesListResponse = Schemas["FavoritesListResponse"];

export type FavoritesExistsResponse = Schemas["FavoritesExistsResponse"];

export type FavoriteProjectsResponse = Schemas["FavoriteProjectsResponse"];

export type FavoriteCreateInput = Schemas["FavoriteCreate"];

/** `FavoriteCreateResponse` with the minimal favorite filled out to a full `Favorite`. */
export type FavoriteUpsertResponse = Omit<Schemas["FavoriteCreateResponse"], "favorite"> & {
  favorite: Favorite;
};

export async function listFavorites(itemType?: FavoriteItemType, excerptAgreementUuid?: string): Promise<Favorite[]> {
  const res = await apiGet<FavoritesListResponse>(
    "v1/me/favorites",
    itemType ? { item_type: itemType, excerpt_agreement_uuid: excerptAgreementUuid } : undefined,
  );
  return res.favorites;
}

export async function listFavoriteProjects(): Promise<FavoriteProject[]> {
  const res = await apiGet<FavoriteProjectsResponse>("v1/me/favorite-projects");
  return res.projects;
}

export async function createProject(
  input: Schemas["ProjectCreate"],
): Promise<FavoriteProject> {
  const res = await apiPost<Schemas["FavoriteProjectCreateResponse"]>(
    "v1/me/favorite-projects",
    input,
  );
  return res.project;
}

export async function patchProject(
  id: string,
  input: Schemas["ProjectUpdate"],
): Promise<FavoriteProject> {
  const res = await apiPatch<Schemas["FavoriteProjectResponse"]>(
    `v1/me/favorite-projects/${id}`,
    input,
  );
  return res.project;
}

export async function deleteProject(
  id: string,
  reassignProjectId?: string,
): Promise<Schemas["FavoriteProjectDeleteResponse"]> {
  return apiRequest<Schemas["FavoriteProjectDeleteResponse"]>(`v1/me/favorite-projects/${id}`, {
    method: "DELETE",
    // A blank id means "no reassignment": leave it out of the query.
    params: { reassign_project_id: reassignProjectId || undefined },
  });
}

export async function bulkMoveFavorites(
  favoriteIds: string[],
  projectId: string,
): Promise<Schemas["FavoritesBulkMoveResponse"]> {
  return apiPost<Schemas["FavoritesBulkMoveResponse"]>(
    "v1/me/favorites/bulk-move",
    { favorite_ids: favoriteIds, project_id: projectId },
  );
}

export async function bulkCopyFavorites(
  favoriteIds: string[],
  projectIds: string[],
): Promise<Schemas["FavoritesBulkCopyResponse"]> {
  return apiPost<Schemas["FavoritesBulkCopyResponse"]>(
    "v1/me/favorites/bulk-copy",
    { favorite_ids: favoriteIds, project_ids: projectIds },
  );
}

// The server takes at most this many tags in one request.
const TAGS_PER_REQUEST = 20;

export async function bulkUpdateFavoriteTags(
  favoriteIds: string[],
  tagIds: string[],
  action: Schemas["FavoritesBulkTags"]["action"],
  // Gets the answer of each part that another follows. Those tags stay saved
  // if a later part fails.
  onPartSaved?: (saved: Schemas["FavoritesBulkTagsResponse"]) => void,
): Promise<Schemas["FavoritesBulkTagsResponse"]> {
  // Adding or removing a tag again does no harm, so a retry completes a partial change.
  for (let start = 0; ; start += TAGS_PER_REQUEST) {
    const response = await apiPost<Schemas["FavoritesBulkTagsResponse"]>("v1/me/favorites/bulk-tags", {
      favorite_ids: favoriteIds,
      tag_ids: tagIds.slice(start, start + TAGS_PER_REQUEST),
      action,
    });
    // Each answer lists all the tags of each favorite, so the last one is complete.
    if (start + TAGS_PER_REQUEST >= tagIds.length) return response;
    onPartSaved?.(response);
  }
}

// Each UUID costs 39 characters of query string, and the API server rejects a
// request line over 4,094 bytes ("Request Line is too large"). An agreement
// with more than about 100 sections went over that in one request, so the
// check goes out in batches: 90 uuids are about 3,600 characters. The batches
// succeed or fail as one, so a caller that retries on failure retries them all.
export const FAVORITES_EXISTS_BATCH_SIZE = 90;

export async function favoritesExists(
  itemType: FavoriteItemType,
  itemUuids: string[],
): Promise<Record<string, string>> {
  if (itemUuids.length === 0) return {};
  const batches: string[][] = [];
  for (let start = 0; start < itemUuids.length; start += FAVORITES_EXISTS_BATCH_SIZE) {
    batches.push(itemUuids.slice(start, start + FAVORITES_EXISTS_BATCH_SIZE));
  }
  const responses = await Promise.all(
    batches.map((batch) => {
      return apiGet<FavoritesExistsResponse>("v1/me/favorites/exists", {
        item_type: itemType,
        item_uuids: batch.join(","),
      });
    }),
  );
  return Object.assign({}, ...responses.map((res) => res.favorites)) as Record<string, string>;
}

export async function upsertFavorite(
  input: FavoriteCreateInput,
): Promise<FavoriteUpsertResponse> {
  const response = await apiPost<Schemas["FavoriteCreateResponse"]>(
    "v1/me/favorites?view=minimal",
    input,
  );
  return {
    ...response,
    favorite: {
      ...response.favorite,
      project_ids: response.favorite.project_ids ?? [response.favorite.project_id],
      agreement_uuid: null,
      tags: [],
    },
  };
}

export async function patchFavorite(
  id: string,
  input: Schemas["FavoriteUpdate"],
): Promise<Schemas["FavoriteResponse"]> {
  return apiPatch<Schemas["FavoriteResponse"]>(`v1/me/favorites/${id}`, input);
}

export async function deleteFavorite(id: string): Promise<void> {
  await apiDelete<Schemas["FavoriteDeletedResponse"]>(`v1/me/favorites/${id}`);
}

export async function listTags(): Promise<FavoriteTag[]> {
  const res = await apiGet<Schemas["FavoriteTagListResponse"]>("v1/me/tags");
  return res.tags;
}

export async function createTag(
  input: Schemas["TagCreate"],
): Promise<Schemas["FavoriteTagCreateResponse"]> {
  return apiPost<Schemas["FavoriteTagCreateResponse"]>("v1/me/tags", input);
}

export async function patchTag(
  id: string,
  input: Schemas["TagUpdate"],
): Promise<FavoriteTag> {
  const res = await apiPatch<Schemas["FavoriteTagResponse"]>(`v1/me/tags/${id}`, input);
  return res.tag;
}

export async function deleteTag(id: string): Promise<void> {
  await apiDelete<Schemas["FavoriteDeletedResponse"]>(`v1/me/tags/${id}`);
}

export async function getFavoriteTags(favoriteId: string): Promise<FavoriteTag[]> {
  const res = await apiGet<Schemas["FavoriteTagsResponse"]>(`v1/me/favorites/${favoriteId}/tags`);
  return res.tags;
}
