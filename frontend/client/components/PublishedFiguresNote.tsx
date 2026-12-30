import { useEffect, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Button } from "@/components/ui/button";
import { formatDateValue } from "@/lib/format-utils";
import { published } from "@/lib/published-release";
import { returnFocusToSection } from "@/lib/restore-focus";

/** Names the parts of the page that still show built-in figures. Only those get the date. */
type Parts = readonly (string | false | null | undefined)[];

function describe(parts: Parts, singular: string, plural: string) {
  const old = parts.filter((part) => typeof part === "string");
  // If nothing on the page is live, the parts need no names.
  const names = parts.length > 1 && old.length === parts.length ? ["figures"] : old;
  const one = names.length === 1 && !names[0].endsWith("s");
  return `The latest ${new Intl.ListFormat("en-US").format(names)} ${one ? singular : plural}. `
    + `${one ? "This is" : "These are"} from the ${formatDateValue(published?.version)} release.`;
}

/** A normal answer comes sooner, so the note does not flash on each visit. */
const SLOW_MS = 2_000;

/**
 * Goes with the figures built into the page when the live ones do not load.
 * Crawlers cannot always reach the API. Without the built-in figures, the page
 * they see is an error message, and they leave it out of search results.
 */
export function PublishedFiguresNote({ parts = ["figures"], loading = false }: { parts?: Parts; loading?: boolean }) {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    if (!loading) return;
    const timer = setTimeout(() => setSlow(true), SLOW_MS);
    return () => clearTimeout(timer);
  }, [loading]);
  const client = useQueryClient();
  if (!parts.some(Boolean) || (loading && !slow)) return null;
  // One press repeats every request that failed, since a page can have several.
  const retry = () => void client.refetchQueries({ type: "active", predicate: ({ state }) => state.status === "error" });
  return (
    // Google ignores data-nosnippet on a paragraph.
    <div role="status" data-nosnippet="" className="flex flex-wrap items-center gap-3 text-sm text-muted-foreground">
      {describe(parts, loading ? "is still loading" : "did not load", loading ? "are still loading" : "did not load")}
      {!loading && (
        <Button ref={returnFocusToSection} variant="outline" size="sm" onClick={retry}>Try again</Button>
      )}
    </div>
  );
}
