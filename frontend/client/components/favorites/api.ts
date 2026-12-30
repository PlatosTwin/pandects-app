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
 * Looks up each unique uuid in one request per 500 uuids. Uuids that the
 * server omits are no longer available and resolve to null. The result has no
 * entry for a uuid whose request failed: a retry can still find it.
 */
async function fetchInChunks<T>(
  uuids: string[],
  fetchChunk: (chunk: string[]) => Promise<Record<string, T> | undefined>,
): Promise<Partial<Record<string, T | null>>> {
  const unique = Array.from(new Set(uuids.filter(Boolean)));
  const out: Partial<Record<string, T | null>> = {};
  for (let i = 0; i < unique.length; i += FAVORITES_BATCH_LIMIT) {
    const chunk = unique.slice(i, i + FAVORITES_BATCH_LIMIT);
    let found: Record<string, T>;
    try {
      found = (await fetchChunk(chunk)) ?? {};
    } catch {
      continue;
    }
    for (const uuid of chunk) {
      out[uuid] = found[uuid] ?? null;
    }
  }
  return out;
}

/** Keeps a complete batch for 5 minutes. After a failed request, the next visit or reconnect asks again. */
export function batchStaleTime(uuids: string[]) {
  return ({ state }: { state: { data?: Partial<Record<string, unknown>> } }) =>
    uuids.every((uuid) => state.data?.[uuid] !== undefined) ? 5 * 60 * 1000 : 0;
}

/**
 * Batch-fetches agreement metadata for the favorites page in one request per
 * 500 uuids (instead of one request per favorite).
 */
export function fetchAgreementMetadataBatch(
  agreementUuids: string[],
): Promise<Partial<Record<string, AgreementMetadata | null>>> {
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
 * uuids (instead of one request per favorite). The server omits a uuid that
 * is unknown or belongs to an older version of the agreement.
 */
export function fetchSectionDetailsBatch(
  sectionUuids: string[],
): Promise<Partial<Record<string, SectionDetails | null>>> {
  return fetchInChunks<SectionDetails>(sectionUuids, async (chunk) => {
    const body = await apiPost<components["schemas"]["FavoritesSectionDetailsResponse"]>(
      "v1/me/favorites/section-details",
      { section_uuids: chunk },
      { read: true },
    );
    return body.sections;
  });
}
