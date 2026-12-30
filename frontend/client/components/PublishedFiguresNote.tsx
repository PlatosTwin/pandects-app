import { useEffect, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Button } from "@/components/ui/button";
import { formatDateValue } from "@/lib/format-utils";
import { published } from "@/lib/published-release";
import { returnFocusToSection } from "@/lib/restore-focus";

/** A normal answer comes sooner, so the note does not flash on each visit. */
const SLOW_MS = 2_000;

/**
 * Goes with the figures built into the page when the live ones do not load, or
 * while they are slow.
 * Crawlers cannot always reach the API. Without the built-in figures, the page
 * they see is an error message, and they leave it out of search results.
 */
export function PublishedFiguresNote({ loading = false }: { loading?: boolean }) {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    if (!loading) return;
    const timer = setTimeout(() => setSlow(true), SLOW_MS);
    return () => clearTimeout(timer);
  }, [loading]);
  const client = useQueryClient();
  // One press repeats every request that failed, since a page can have several.
  const retry = () => void client.refetchQueries({ type: "active", predicate: ({ state }) => state.status === "error" });
  if (loading && !slow) return null;
  return (
    // Google ignores data-nosnippet on a paragraph.
    <div role="status" data-nosnippet="" className="flex flex-wrap items-center gap-3 text-sm text-muted-foreground">
      The latest figures {loading ? "are still loading" : "did not load"}. These are from the {formatDateValue(published?.version)} release.
      {!loading && (
        <Button ref={returnFocusToSection} variant="outline" size="sm" onClick={retry}>Try again</Button>
      )}
    </div>
  );
}
