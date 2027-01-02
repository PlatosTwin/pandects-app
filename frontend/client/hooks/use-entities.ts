/** React Query hooks for company and law firm profiles. */
import { useQuery } from "@tanstack/react-query";
import type { EntityKind, EntityNamesResponse, EntityProfile } from "@shared/entities";
import { apiGet } from "@/lib/api/client";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";

/** Profiles change only with a data release. */
const STALE_TIME_MS = 60 * 60 * 1000;

/** An answer with no names means the server cannot say yet, so it is asked again. */
const RECHECK_MS = 60 * 1000;

/** The names that have a profile page. Every name on screen shares one request. */
export function useEntityNames() {
  return useQuery({
    queryKey: keys.entities.names,
    queryFn: ({ signal }) => apiGet<EntityNamesResponse>("v1/entity-names", undefined, { signal }),
    enabled: !IS_SERVER_RENDER,
    staleTime: (query) =>
      Object.keys(query.state.data?.firms ?? {}).length ? STALE_TIME_MS : RECHECK_MS,
    gcTime: STALE_TIME_MS,
    // A name without its link is still readable, so a failure stays quiet, and
    // the names that mount later do not ask again.
    retry: false,
    retryOnMount: false,
  });
}

export function useEntityProfile(kind: EntityKind, slug: string) {
  return useQuery({
    queryKey: keys.entities.profile(kind, slug),
    queryFn: ({ signal }) =>
      apiGet<EntityProfile>(`v1/entities/${kind}/${encodeURIComponent(slug)}`, undefined, { signal }),
    enabled: !IS_SERVER_RENDER,
    staleTime: STALE_TIME_MS,
  });
}
