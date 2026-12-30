import type { components } from "@shared/api.gen";
import { apiPost, apiRequest } from "@/lib/api/client";

import type { AgreementMetadata, SectionDetails } from "./types";

/** The favorites endpoints accept at most 500 IDs per read or write. */
export const FAVORITES_BATCH_LIMIT = 500;

/** Replace every project of a favorite. Its main project stays the main one if the list has it. */
export async function setFavoriteProjects(favoriteId: string, projectIds: string[]): Promise<void> {
  await apiRequest(`v1/me/favorites/${favoriteId}/projects`, { method: "PUT", json: { project_ids: projectIds } });
}

/**
 * Looks up each unique uuid in one request per 500 uuids. Uuids the server
 * omits and every uuid of a failed request resolve to null.
 */
async function fetchInChunks<T>(
  uuids: string[],
  fetchChunk: (chunk: string[]) => Promise<Record<string, T> | undefined>,
): Promise<Record<string, T | null>> {
  const unique = Array.from(new Set(uuids.filter(Boolean)));
  const out: Record<string, T | null> = {};
  for (let i = 0; i < unique.length; i += FAVORITES_BATCH_LIMIT) {
    const chunk = unique.slice(i, i + FAVORITES_BATCH_LIMIT);
    let found: Record<string, T> = {};
    try {
      found = (await fetchChunk(chunk)) ?? {};
    } catch {
      // fall through: chunk resolves to nulls
    }
    for (const uuid of chunk) {
      out[uuid] = found[uuid] ?? null;
    }
  }
  return out;
}

/**
 * Batch-fetches agreement metadata for the favorites page in one request per
 * 500 uuids (instead of one request per favorite). Uuids the server omits
 * (ineligible or unknown) and failed chunks resolve to null so callers can
 * render the "Details unavailable" state.
 */
export function fetchAgreementMetadataBatch(
  agreementUuids: string[],
): Promise<Record<string, AgreementMetadata | null>> {
  return fetchInChunks<AgreementMetadata>(agreementUuids, async (chunk) => {
    const body = await apiPost<components["schemas"]["FavoritesAgreementMetadataResponse"]>(
      "v1/me/favorites/agreement-metadata",
      { agreement_uuids: chunk },
      { read: true },
    );
    return body.agreements;
  });
}

/**
 * Batch-fetches section details for section favorites in one request per 500
 * uuids (instead of one request per favorite). Uuids the server omits (stale
 * xml version or unknown) and failed chunks resolve to null so callers can
 * render the "Details unavailable" state.
 */
export function fetchSectionDetailsBatch(
  sectionUuids: string[],
): Promise<Record<string, SectionDetails | null>> {
  return fetchInChunks<SectionDetails>(sectionUuids, async (chunk) => {
    const body = await apiPost<components["schemas"]["FavoritesSectionDetailsResponse"]>(
      "v1/me/favorites/section-details",
      { section_uuids: chunk },
      { read: true },
    );
    return body.sections;
  });
}
