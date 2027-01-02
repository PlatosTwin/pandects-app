import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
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

/**
 * Goes with the figures built into the page when the live ones do not load.
 * Crawlers cannot always reach the API. Without the built-in figures, the page
 * they see is an error message, and they leave it out of search results.
 */
export function PublishedFiguresNote({ parts = ["figures"] }: { parts?: Parts }) {
  const client = useQueryClient();
  if (!parts.some(Boolean)) return null;
  // One press repeats every request that failed, since a page can have several.
  const retry = () => void client.refetchQueries({ type: "active", predicate: ({ state }) => state.status === "error" });
  return (
    // Google ignores data-nosnippet on a paragraph.
    <div role="status" data-nosnippet="" className="flex flex-wrap items-center gap-3 text-sm text-muted-foreground">
      {describe(parts, "did not load", "did not load")}
      <Button ref={returnFocusToSection} variant="outline" size="sm" onClick={retry}>Try again</Button>
    </div>
  );
}

/** A normal answer comes sooner, so the line does not flash on each visit. */
const SLOW_MS = 2_000;

/**
 * Dates the built-in figures while the live ones are slow. The line lies over
 * the bottom of the window, so nothing on the page moves when it comes or goes.
 */
export function SlowFiguresNote({ parts }: { parts: Parts }) {
  const loading = parts.some(Boolean);
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    if (!loading) return;
    const timer = setTimeout(() => setSlow(true), SLOW_MS);
    return () => {
      clearTimeout(timer);
      setSlow(false);
    };
  }, [loading]);
  if (!loading || !slow) return null;
  return createPortal(
    <div role="status" data-nosnippet="" className="pointer-events-none fixed inset-x-4 bottom-4 z-40 mx-auto w-fit rounded-md border border-border bg-background px-4 py-2.5 text-sm text-muted-foreground shadow-raised print:hidden">
      {describe(parts, "is still loading", "are still loading")}
    </div>,
    document.body,
  );
}
