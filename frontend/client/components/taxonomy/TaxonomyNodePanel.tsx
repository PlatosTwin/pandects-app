import { useMemo, type ReactNode } from "react";
import { Link, useLocation } from "react-router-dom";
import { ChevronRight, Search } from "lucide-react";

import { EmptyState, ErrorState } from "@/components/StateMessage";
import { Button } from "@/components/ui/button";
import { CopyButton } from "@/components/ui/copy-button";
import { Eyebrow } from "@/components/ui/eyebrow";
import { Skeleton } from "@/components/ui/skeleton";
import {
  useTaxonomy,
  useTaxonomyCounts,
  useTaxonomyNodeExample,
  type TaxonomyKind,
} from "@/hooks/use-taxonomy";
import { UNLABELED_GROUP_IDS } from "@/lib/clause-type-index";
import { cn } from "@/lib/utils";
import { wrapTaxonomyId } from "./wrap-id";
import { formatNumber } from "@/lib/format-utils";
import {
  countNoun,
  indexTaxonomyNodes,
  plainTextFromXml,
  sectionReaderHref,
  taxonomyLevelName,
  taxonomySearchHref,
  truncateAtWord,
} from "@/components/taxonomy/taxonomy-nodes";

const EXAMPLE_MAX_CHARS = 420;

export interface TaxonomyNodePanelProps {
  /** `main` = clause (section) taxonomy, `tax` = tax-clause taxonomy. */
  kind: TaxonomyKind;
  standardId: string;
  /**
   * Called when a parent or child node is chosen inside the panel. Without
   * it, the path and children render as plain text.
   */
  onSelectNode?: (standardId: string) => void;
  /** Heading level of the node title (default h2). */
  titleAs?: "h2" | "h3";
  /** Id for the title element, e.g. for `aria-labelledby`. */
  titleId?: string;
  /** Small text under the count and the id. */
  note?: ReactNode;
  className?: string;
}

/**
 * Detail panel for one taxonomy node: its path, corpus count, standard id, an
 * example section (or tax clause), and a link to search. Everything is
 * resolved from `standardId` through the shared taxonomy, counts, and example
 * caches, so it can render anywhere (the Taxonomy page, a Search popover).
 */
export function TaxonomyNodePanel({
  kind,
  standardId,
  onSelectNode,
  titleAs: TitleTag = "h2",
  titleId,
  note,
  className,
}: TaxonomyNodePanelProps) {
  const {
    taxonomyTree,
    isLoading: isTreeLoading,
    error: treeError,
  } = useTaxonomy({ kind });
  const { counts, isLoading: isCountsLoading } = useTaxonomyCounts({ kind });
  const nodes = useMemo(
    () => (taxonomyTree ? indexTaxonomyNodes(taxonomyTree) : null),
    [taxonomyTree],
  );
  const node = nodes?.get(standardId) ?? null;
  const count = counts ? (counts[standardId] ?? 0) : null;

  if (isTreeLoading) {
    return (
      <div
        className={cn("space-y-3", className)}
        role="status"
        aria-live="polite"
      >
        <span className="sr-only">Loading taxonomy node</span>
        <Skeleton className="h-4 w-24" />
        <Skeleton className="h-6 w-3/4" />
        <Skeleton className="h-20 w-full" />
      </div>
    );
  }
  if (treeError) {
    return (
      <ErrorState variant="inline" error={treeError} className={className} />
    );
  }
  if (!node) {
    return (
      <EmptyState
        variant="inline"
        title="Unknown taxonomy ID"
        body={<span className="wrap-anywhere font-mono">{wrapTaxonomyId(standardId)}</span>}
        className={className}
      />
    );
  }

  const nodeLink = (id: string, label: string) =>
    onSelectNode ? (
      <button
        type="button"
        onClick={() => onSelectNode(id)}
        className="rounded-sm text-left text-primary underline-offset-2 hover:underline focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
      >
        {label}
      </button>
    ) : (
      <span>{label}</span>
    );

  return (
    <div className={cn("space-y-5 wrap-anywhere text-sm", className)}>
      <div className="space-y-1.5">
        <Eyebrow>{taxonomyLevelName(kind, node)}</Eyebrow>
        <TitleTag
          id={titleId}
          className="text-xl font-semibold leading-snug tracking-tight text-foreground"
        >
          {node.label}
        </TitleTag>
        {node.path.length > 0 ? (
          <nav aria-label="Parent path">
            <ol className="flex flex-wrap items-center gap-x-1 gap-y-0.5 text-muted-foreground">
              {node.path.map((ancestor, index) => (
                <li
                  key={ancestor.id}
                  className="inline-flex items-center gap-1"
                >
                  {index > 0 ? (
                    <ChevronRight
                      className="h-3.5 w-3.5 shrink-0"
                      aria-hidden="true"
                    />
                  ) : null}
                  {nodeLink(ancestor.id, ancestor.label)}
                </li>
              ))}
            </ol>
          </nav>
        ) : null}
      </div>

      <dl className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-1 border-y border-border py-3 last:border-b-0">
        <dt className="text-muted-foreground">Labeled</dt>
        <dd className="font-medium tabular-nums text-foreground">
          {isCountsLoading ? (
            <Skeleton className="h-4 w-24" />
          ) : count === null ? (
            "Unavailable"
          ) : (
            `${formatNumber(count)} ${countNoun(kind, count)}`
          )}
        </dd>
        <dt className="col-span-2 mt-2 text-muted-foreground">Standard ID</dt>
        <dd className="col-span-2 flex min-w-0 items-center justify-between gap-2">
          <span className="min-w-0 text-balance font-mono text-xs text-foreground">
            {wrapTaxonomyId(node.id)}
          </span>
          <CopyButton
            value={node.id}
            label="Copy standard ID"
            className="-my-1"
          />
        </dd>
      </dl>

      {note ? <p className="text-xs text-muted-foreground">{note}</p> : null}

      {UNLABELED_GROUP_IDS.has(node.id) ? null : (
        <Button asChild size="sm" className="w-full sm:w-auto">
          <Link to={taxonomySearchHref(kind, node.id)}>
            <Search aria-hidden="true" />
            Find in search
          </Link>
        </Button>
      )}

      {node.children.length > 0 ? (
        <section aria-label="Contains" className="space-y-2">
          <Eyebrow>Contains</Eyebrow>
          <ul className="divide-y divide-border">
            {node.children.map((child) => (
              <li
                key={child.id}
                className="flex items-baseline justify-between gap-3 py-1.5"
              >
                {nodeLink(child.id, child.label)}
                {counts ? (
                  <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
                    {formatNumber(counts[child.id] ?? 0)}
                  </span>
                ) : null}
              </li>
            ))}
          </ul>
        </section>
      ) : null}

      {count === 0 ? null : <NodeExample kind={kind} standardId={node.id} />}
    </div>
  );
}

function NodeExample({
  kind,
  standardId,
}: {
  kind: TaxonomyKind;
  standardId: string;
}) {
  const location = useLocation();
  const { example, isLoading, error } = useTaxonomyNodeExample(
    kind,
    standardId,
  );
  const heading = kind === "tax" ? "Example clause" : "Example section";

  let body;
  if (isLoading) {
    body = (
      <div className="space-y-2" role="status" aria-live="polite">
        <span className="sr-only">Loading example</span>
        <Skeleton className="h-4 w-2/3" />
        <Skeleton className="h-16 w-full" />
      </div>
    );
  } else if (error) {
    body = <ErrorState variant="inline" error={error as Error} />;
  } else if (!example) {
    body = <p className="text-muted-foreground">No example found.</p>;
  } else {
    const text = truncateAtWord(
      example.bodyFormat === "xml"
        ? plainTextFromXml(example.body)
        : example.body,
      EXAMPLE_MAX_CHARS,
    );
    body = (
      <figure className="space-y-2 border-t border-border pt-3">
        <figcaption className="space-y-0.5">
          <p className="font-medium text-foreground">
            {example.target} / {example.acquirer}
          </p>
          <p className="text-xs text-muted-foreground">
            {[example.year, example.heading].filter(Boolean).join(" · ")}
          </p>
        </figcaption>
        <blockquote className="text-sm leading-relaxed text-secondary-foreground">
          {text}
        </blockquote>
        <Link
          to={sectionReaderHref(
            example.agreementUuid,
            example.sectionUuid,
            `${location.pathname}${location.search}`,
          )}
          className="inline-flex text-sm font-medium text-primary underline-offset-2 hover:underline"
        >
          Open in agreement
        </Link>
      </figure>
    );
  }

  return (
    <section aria-label={heading} className="space-y-2">
      <Eyebrow>{heading}</Eyebrow>
      {body}
    </section>
  );
}
