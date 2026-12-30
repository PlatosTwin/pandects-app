import { Link } from "react-router-dom";
import { ArrowRight, History } from "lucide-react";
import { indexClauseTypeLabels } from "@/lib/clause-type-index";
import type { ClauseTypeTree } from "@/lib/clause-types";
import { returnFocusToSection } from "@/lib/restore-focus";
import { buildSearchStateParams, createEmptySearchFilters } from "@/lib/url-params";
import type { SearchMode, SearchQueryFilters } from "@shared/search";
import { MODE_NOUNS, type RecentSearch } from "./search-ui";

export interface StarterQuery {
  key: string;
  label: string;
  hint: string;
  href: string;
}

function hrefFor(mode: SearchMode, patch: Partial<SearchQueryFilters>): string {
  const params = buildSearchStateParams({
    filters: { ...createEmptySearchFilters(), ...patch },
    mode,
    sortBy: "year",
    sortDirection: "desc",
  });
  return `/search?${params.toString()}`;
}

interface StarterSpec {
  key: string;
  label: string;
  hint: string;
  mode: SearchMode;
  clauseId?: string;
  patch?: Partial<SearchQueryFilters>;
}

const SECTION_STARTERS: StarterSpec[] = [
  {
    key: "mae-definition",
    label: "MAE definition",
    hint: "Keyword “Material Adverse Effect means”",
    mode: "sections",
    patch: { text_query: "Material Adverse Effect means" },
  },
  {
    key: "mae-condition",
    label: "MAE closing condition",
    hint: "Clause type",
    mode: "sections",
    clauseId: "ma.condition.no_mae",
  },
  {
    key: "termination-fee",
    label: "Target termination fee",
    hint: "Clause type",
    mode: "sections",
    clauseId: "ma.termination.fee.target",
  },
  {
    key: "reverse-termination-fee",
    label: "Reverse termination fee",
    hint: "Keyword “reverse termination fee”",
    mode: "sections",
    patch: { text_query: "reverse termination fee" },
  },
  {
    key: "specific-performance",
    label: "Specific performance",
    hint: "Clause type",
    mode: "sections",
    clauseId: "ma.specific_performance",
  },
  {
    key: "deals-2025",
    label: "Deals from 2025",
    hint: "All deals with 2025 agreements",
    mode: "transactions",
    patch: { year: ["2025"] },
  },
];

// Tax groups can share a label with one of their children. A group ID includes
// clauses assigned to the group itself as well as every child.
const TAX_STARTERS = [
  { id: "tax.election.338h10", label: "Sections 338, 336, and similar elections" },
  { id: "tax.nav.deal.allocation", label: "Purchase price allocation" },
  { id: "tax.indemnity.obligation", label: "Tax indemnity obligation" },
  { id: "tax.nav.indemnity.straddle", label: "Straddle period allocation" },
  { id: "tax.nav.transfer_withholding.transfer", label: "Transfer taxes" },
];

/** Starter queries for the mode; ones whose clause type isn't in the taxonomy are left out. */
export function buildStarterQueries(
  mode: SearchMode,
  sectionTree: ClauseTypeTree,
  taxTree: ClauseTypeTree,
): StarterQuery[] {
  if (mode === "tax") {
    const labels = indexClauseTypeLabels(taxTree);
    return TAX_STARTERS.filter(({ id }) => labels[id]).map(({ id, label }) => ({
      key: id, label, hint: "Tax clause type", href: hrefFor("tax", { clauseType: [id] }),
    }));
  }
  const labels = indexClauseTypeLabels(sectionTree);
  return SECTION_STARTERS.flatMap((spec) => {
    let patch = spec.patch ?? {};
    if (spec.clauseId) {
      if (!labels[spec.clauseId]) return [];
      patch = { ...patch, clauseType: [spec.clauseId] };
    }
    return [{ key: spec.key, label: spec.label, hint: spec.hint, href: hrefFor(spec.mode, patch) }];
  });
}

export function SearchEmptyState({
  mode,
  starters,
  recent,
  isLoadingStarters,
}: {
  mode: SearchMode;
  starters: StarterQuery[];
  recent: RecentSearch[];
  isLoadingStarters: boolean;
}) {
  return (
    <div ref={returnFocusToSection} className="space-y-8 py-2 sm:py-5">
      <div>
        <h2 className="text-2xl font-semibold tracking-tight text-foreground sm:text-3xl">
          {mode === "tax" ? "Find tax clause precedents" : "Find clauses across agreements"}
        </h2>
        <p className="mt-2 text-sm text-muted-foreground sm:text-base">
          Pick a {mode === "tax" ? "tax clause type" : "clause type"}
          {mode === "tax" ? "" : ", type a keyword,"} or set a filter. Results update as you go.
        </p>
      </div>

      <section aria-labelledby="starter-queries-heading">
        <h3 id="starter-queries-heading" className="text-sm font-semibold text-foreground">
          Try a search
        </h3>
        {isLoadingStarters && starters.length === 0 ? (
          <p className="mt-2 text-sm text-muted-foreground">Loading clause types…</p>
        ) : (
          <ul className="mt-3 grid gap-x-8 rounded-xl bg-card px-4 shadow-raised sm:grid-cols-2">
            {starters.map((starter) => (
              <li key={starter.key} className="border-t first:border-t-0 sm:nth-2:border-t-0">
                <Link
                  to={starter.href}
                  className="group -mx-2 flex h-full items-center justify-between gap-3 rounded-lg px-2 py-4 text-foreground transition-colors hover:bg-muted/60 hover:text-primary focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
                >
                  <span className="min-w-0">
                    <span className="block text-base font-medium tracking-tight">{starter.label}</span>
                    <span className="mt-0.5 block text-sm text-muted-foreground">{starter.hint}</span>
                  </span>
                  <ArrowRight className="mr-1 h-4 w-4 shrink-0 motion-safe:transition-transform motion-safe:group-hover:translate-x-0.5" aria-hidden="true" />
                </Link>
              </li>
            ))}
          </ul>
        )}
      </section>

      {recent.length > 0 ? (
        <section aria-labelledby="recent-searches-heading">
          <h3 id="recent-searches-heading" className="text-sm font-semibold text-foreground">
            Recent searches
          </h3>
          <ul className="mt-3 divide-y divide-border rounded-xl bg-card px-4 shadow-raised">
            {recent.map((entry) => (
              <li key={entry.search}>
                <Link
                  to={`/search?${entry.search}`}
                  className="-mx-2 flex items-center gap-3 rounded-lg px-2 py-3 text-sm text-foreground hover:bg-muted/60 hover:text-primary focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
                >
                  <History className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
                  <span className="min-w-0 truncate">{entry.label}</span>
                  <span className="sr-only">({MODE_NOUNS[entry.mode].title})</span>
                </Link>
              </li>
            ))}
          </ul>
        </section>
      ) : null}
    </div>
  );
}
