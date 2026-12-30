import { useQuery } from "@tanstack/react-query";
import { listFavorites } from "@/lib/favorites-api";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";

export function useSavedExcerpts(userId: string | undefined, agreementUuid?: string) {
  const key = keys.favorites.excerpts(userId ?? null);
  return useQuery({
    queryKey: agreementUuid ? [...key, agreementUuid] : key,
    queryFn: () => agreementUuid ? listFavorites("excerpt", agreementUuid) : listFavorites("excerpt"),
    enabled: !IS_SERVER_RENDER && !!userId,
    staleTime: 0,
    gcTime: 0,
    retry: false,
    refetchOnWindowFocus: false,
  });
}
