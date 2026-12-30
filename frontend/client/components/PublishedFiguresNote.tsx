import { Button } from "@/components/ui/button";
import { formatDateValue } from "@/lib/format-utils";
import { published } from "@/lib/published-release";

/**
 * Goes with the figures built into the page when the live ones do not load.
 * Crawlers cannot always reach the API. Without the built-in figures, the page
 * they see is an error message, and they leave it out of search results.
 */
export function PublishedFiguresNote({ onRetry }: { onRetry: () => void }) {
  return (
    <p role="status" data-nosnippet="" className="flex flex-wrap items-center gap-3 text-sm text-muted-foreground">
      The latest figures did not load. These are from the {formatDateValue(published?.version)} release.
      <Button variant="outline" size="sm" onClick={onRetry}>Try again</Button>
    </p>
  );
}
