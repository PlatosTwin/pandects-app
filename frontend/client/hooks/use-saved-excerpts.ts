import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useFavorites } from "@/contexts/FavoritesContext";
import { listFavorites, type Favorite } from "@/lib/favorites-api";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";

export function useSavedExcerpts(userId: string, agreementUuid?: string) {
  const key = keys.favorites.excerpts(userId);
  return useQuery({
    queryKey: agreementUuid ? [...key, agreementUuid] : key,
    queryFn: () => agreementUuid ? listFavorites("excerpt", agreementUuid) : listFavorites("excerpt"),
    enabled: !IS_SERVER_RENDER,
    staleTime: 0,
    gcTime: 0,
    retry: false,
    refetchOnWindowFocus: false,
  });
}

export function useRemoveExcerpt(userId: string, onRemoved?: () => void) {
  const client = useQueryClient();
  const { deleteFavorite } = useFavorites();
  return useMutation({
    gcTime: 0,
    mutationFn: (fav: Favorite) => deleteFavorite("excerpt", fav.item_uuid, fav.id),
    onSuccess: (_, fav) => {
      // Favorites, Account excerpts and the agreement's saved list share this prefix.
      const queryKey = keys.favorites.list(userId);
      client.setQueriesData<Favorite[]>({ queryKey }, items => items?.filter(item => item.id !== fav.id));
      // A list refresh started by another save could still contain this excerpt.
      void client.invalidateQueries({ queryKey, fetchStatus: "fetching" });
      onRemoved?.();
    },
  });
}
