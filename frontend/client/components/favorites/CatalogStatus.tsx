import { Button } from "@/components/ui/button";
import { useFavorites } from "@/contexts/FavoritesContext";

/** A failed refresh can leave usable choices in the list. */
export function CatalogStatus({ name, empty }: { name: "tags" | "projects"; empty?: string }) {
  const favorites = useFavorites();
  const { status, fetchStatus, refetch } =
    name === "tags" ? favorites.tagCatalog : favorites.projectCatalog;
  const hasItems = favorites[name].length > 0;
  if (status === "success") {
    return !hasItems && empty ? <p className="text-xs text-muted-foreground">{empty}</p> : null;
  }
  if (fetchStatus !== "idle" || status === "pending") {
    return (
      <p role="status" className="text-sm text-muted-foreground">
        {fetchStatus === "paused" ? `Waiting for a connection to load ${name}.` : `Loading ${name}…`}
      </p>
    );
  }
  return (
    <div role="alert" className="flex flex-wrap items-center gap-x-2 text-sm">
      <span>Couldn’t {hasItems ? "refresh" : "load"} {name}.</span>
      <Button
        type="button"
        variant="link"
        size="sm"
        className="h-9 px-0"
        onClick={() => void refetch({ cancelRefetch: false })}
      >
        Retry {name}
      </Button>
    </div>
  );
}
