import { useQuery, useQueryClient } from "@tanstack/react-query";
import { returnNotesOfRemoved } from "@/components/favorites/use-note-draft";
import { useFavorites } from "@/contexts/FavoritesContext";
import { listFavorites } from "@/lib/favorites-api";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";

export function useSavedExcerpts(userId: string | undefined, agreementUuid?: string) {
  const client = useQueryClient();
  const { noteDrafts } = useFavorites();
  const key = keys.favorites.excerpts(userId ?? null);
  const queryKey = agreementUuid ? [...key, agreementUuid] : key;
  return useQuery({
    queryKey,
    queryFn: async ({ signal }) => {
      const rows = await (agreementUuid ? listFavorites("excerpt", agreementUuid) : listFavorites("excerpt"));
      signal.throwIfAborted();
      returnNotesOfRemoved(noteDrafts, client.getQueryData(queryKey), rows);
      return rows;
    },
    enabled: !IS_SERVER_RENDER && !!userId,
    staleTime: 0,
    gcTime: 0,
    retry: false,
    refetchOnWindowFocus: false,
  });
}
