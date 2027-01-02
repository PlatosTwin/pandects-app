import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { ArrowLeft, ArrowRight, Filter, X } from "lucide-react";
import { MetaLine, Parties } from "@/pages/search/ResultBits";
import { PageShell } from "@/components/PageShell";
import { EmptyState } from "@/components/StateMessage";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { buildAgreementHref } from "@/lib/agreement-links";
import { cn } from "@/lib/utils";
import type { TaxClauseSearchResult } from "@shared/tax-clauses";
import {
  buildCompareHref,
  compareOriginSearch,
  editComparison,
  loadCompareClauses,
  showComparison,
  TAX_COMPARE_MAX,
  TAX_COMPARE_MIN,
} from "@/lib/tax-compare-handoff";
import { extractNgrams, highlightPhrase } from "@/lib/ngram-analysis";
import { restoreFocus } from "@/lib/restore-focus";

const MAX_PHRASES = 60;

const removeLabel = ({ target, acquirer, anchor_label }: TaxClauseSearchResult) =>
  `Remove from compare: ${target?.trim() || "Unknown target"}, Acquirer: ${acquirer?.trim() || "Unknown acquirer"}${anchor_label ? `, Clause ${anchor_label}` : ""}`;

export default function TaxClauseCompare() {
  const location = useLocation();
  const navigate = useNavigate();
  // The originating search travels as `from`, so Back restores its filters.
  const backHref = compareOriginSearch(new URLSearchParams(location.search).get("from"));
  // A reader link borrows the earlier entry's selection via its origin fragment.
  // The first edit after returning must leave that earlier entry intact.
  const entryComparison: string | undefined = location.state?.taxComparison;
  const taxComparison = entryComparison ?? location.hash.slice(1);
  const clauses = useMemo(() => loadCompareClauses(taxComparison), [taxComparison]);
  useEffect(() => showComparison(taxComparison), [taxComparison]);
  const [selectedPhrase, setSelectedPhrase] = useState<string | null>(null);
  const [typeFilter, setTypeFilter] = useState<string>("all");
  const [minN, setMinN] = useState<number>(3);
  const [maxN, setMaxN] = useState<number>(6);

  // Labels come with each search result; an id without one shows as the id.
  const labelById = useMemo(() => {
    const labels = new Map<string, string>();
    clauses.forEach((c) =>
      c.tax_standard_ids.forEach((id) => {
        const label = c.tax_standard_id_labels?.[id]?.trim();
        if (label || !labels.has(id)) labels.set(id, label || id);
      }),
    );
    return labels;
  }, [clauses]);
  const typeOptions = useMemo(
    () => [...labelById].sort(([, a], [, b]) => a.localeCompare(b)),
    [labelById],
  );

  const filteredClauses = useMemo(() => {
    if (typeFilter === "all") return clauses;
    return clauses.filter((c) => c.tax_standard_ids.includes(typeFilter));
  }, [clauses, typeFilter]);

  const foundPhrases = useMemo(() => {
    if (filteredClauses.length < TAX_COMPARE_MIN) return [];
    return extractNgrams(
      filteredClauses.map((c) => c.clause_text ?? ""),
      { minN, maxN, minClauseCount: 2, topK: MAX_PHRASES + 1 },
    );
  }, [filteredClauses, minN, maxN]);
  const phrases = foundPhrases.slice(0, MAX_PHRASES);

  if (selectedPhrase && !phrases.some((entry) => entry.phrase === selectedPhrase)) {
    setSelectedPhrase(null);
  }

  const backRef = useRef<HTMLAnchorElement>(null);
  const typeFilterRef = useRef<HTMLButtonElement>(null);
  const removeRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const removedIndex = useRef<number | null>(null);
  useLayoutEffect(() => {
    if (removedIndex.current === null) return;
    const index = Math.min(removedIndex.current, filteredClauses.length - 1);
    removedIndex.current = null;
    (removeRefs.current[index] ?? backRef.current)?.focus();
  }, [filteredClauses]);

  const replaceClauses = (next: TaxClauseSearchResult[]) => {
    const edited = editComparison(taxComparison, next, entryComparison);
    navigate(buildCompareHref(backHref), { replace: true, state: { taxComparison: edited } });
  };

  const clearAll = () => {
    removedIndex.current = 0;
    replaceClauses([]);
  };

  const showAllClauses = () => {
    setTypeFilter("all");
    typeFilterRef.current?.focus();
  };

  const removeClause = (id: string, index: number) => {
    if (clauses.length === 1) return clearAll();
    const next = clauses.filter((c) => c.id !== id);
    if (typeFilter !== "all" && !next.some((clause) => clause.tax_standard_ids.includes(typeFilter))) {
      showAllClauses();
    } else {
      removedIndex.current = index;
    }
    replaceClauses(next);
  };

  const readerHref = (r: TaxClauseSearchResult) =>
    buildAgreementHref({
      agreementUuid: r.agreement_uuid,
      sectionUuid: r.section_uuid,
      from: { ...location, hash: `#${taxComparison}` },
    });

  const backLink = (
    <Button asChild variant="outline" size="sm">
      <Link ref={backRef} to={backHref} state={{ fromComparison: taxComparison }}>
        <ArrowLeft className="mr-1.5 h-4 w-4" aria-hidden="true" />
        Back to tax search
      </Link>
    </Button>
  );

  if (clauses.length === 0) {
    return (
      <PageShell layout="data" title="Tax clause comparison">
        <EmptyState
          title="Nothing to compare yet"
          body={`Select ${TAX_COMPARE_MIN}–${TAX_COMPARE_MAX} tax clauses from the search page, then click Compare to surface common drafting language. A comparison stays in the tab where you made it, so a link to this page does not carry the clauses.`}
          action={backLink}
        />
      </PageShell>
    );
  }

  const phraseLengthControls = (
    <div className="flex max-w-full flex-wrap items-center gap-2 text-sm text-muted-foreground max-md:order-last max-md:w-full">
      <span>Phrase length</span>
      <Select
        value={String(minN)}
        onValueChange={(v) => {
          const next = Number(v);
          setMinN(next);
          setMaxN((prev) => Math.max(prev, next));
        }}
      >
        <SelectTrigger className="h-8 w-16" aria-label="Shortest phrase length">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {[2, 3, 4, 5].map((n) => (
            <SelectItem key={n} value={String(n)}>
              {n}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      <span>–</span>
      <Select
        value={String(maxN)}
        onValueChange={(v) => {
          const next = Number(v);
          setMaxN(next);
          setMinN((prev) => Math.min(prev, next));
        }}
      >
        <SelectTrigger className="h-8 w-16" aria-label="Longest phrase length">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {[4, 5, 6, 7, 8, 10].map((n) => (
            <SelectItem key={n} value={String(n)}>
              {n}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  );

  const paired = filteredClauses.length > 1;
  return (
    <PageShell layout="data" title="Tax clause comparison" actions={backLink}>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-3 border-y border-border py-3">
        <div className="flex min-w-0 flex-1 items-center gap-2 sm:max-w-64">
          <Filter className="hidden size-4 shrink-0 text-muted-foreground sm:block" aria-hidden="true" />
          <Select value={typeFilter} onValueChange={setTypeFilter}>
            <SelectTrigger ref={typeFilterRef} className="h-9 min-w-0" aria-label="Filter by tax type">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All tax types</SelectItem>
              {typeOptions.map(([sid, label]) => (
                <SelectItem key={sid} value={sid}>
                  {label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        {phraseLengthControls}
        <div className="ml-auto flex items-center gap-1 text-sm text-muted-foreground sm:gap-3">
          <span className="tabular-nums">
            {filteredClauses.length === clauses.length
              ? `${clauses.length} selected`
              : `${filteredClauses.length} of ${clauses.length} shown`}
          </span>
          <Button
            variant="ghost"
            size="sm"
            className="px-1.5 text-primary"
            onClick={clearAll}
          >
            Clear all
          </Button>
        </div>
      </div>

      {paired ? (
        <section className="py-5">
          <div className="mb-2 flex min-h-8 items-center justify-between gap-2">
            <h2 className="text-sm font-semibold tracking-tight text-foreground sm:text-base">
              Common drafting phrases{" "}
              <span className="ml-1 text-sm font-normal tabular-nums text-muted-foreground">
                {foundPhrases.length > MAX_PHRASES ? `top ${MAX_PHRASES}` : phrases.length}
              </span>
            </h2>
            {selectedPhrase && (
              <Button
                variant="ghost"
                size="sm"
                className="h-8 shrink-0 px-1.5 text-primary"
                aria-label="Clear highlight"
                onClick={(event) => {
                  // This button goes away with the highlight. Return to the phrase.
                  const phrase = event.currentTarget.closest("section")?.querySelector<HTMLElement>('[aria-pressed="true"]');
                  setSelectedPhrase(null);
                  restoreFocus(() => phrase);
                }}
              >
                <span>Clear<span className="hidden sm:inline"> highlight</span></span>
              </Button>
            )}
          </div>
          {phrases.length === 0 ? (
            <p className="text-sm text-muted-foreground">
              No shared phrases found. Try widening the phrase length range or clearing the tax type filter.
            </p>
          ) : (
            <div className="-m-1 flex max-h-36 flex-wrap gap-2 overflow-y-auto p-1">
              {phrases.map((p) => {
                const isSelected = selectedPhrase === p.phrase;
                return (
                  <button
                    key={p.phrase}
                    type="button"
                    aria-pressed={isSelected}
                    onClick={() => setSelectedPhrase(isSelected ? null : p.phrase)}
                    className={cn(
                      "inline-flex max-w-full items-center gap-2 rounded-md border px-2.5 py-1.5 text-left text-xs transition-colors focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring",
                      isSelected
                        ? "border-primary bg-primary/10 text-primary"
                        : "border-border bg-background text-foreground hover:border-primary/40 hover:bg-muted/40",
                    )}
                  >
                    <span className="wrap-anywhere font-medium">{p.phrase}</span>
                    <span className="shrink-0 tabular-nums text-muted-foreground">
                      {p.clauseCount}/{filteredClauses.length}
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </section>
      ) : (
        <p className="pt-4 text-sm text-muted-foreground">
          {clauses.length > 1 ? (
            <button type="button" className="text-primary hover:underline" onClick={showAllClauses}>
              Show all {clauses.length} clauses to compare
            </button>
          ) : "Select at least two clauses in tax search to find shared phrases."}
        </p>
      )}

      <section aria-label="Clauses">
        <div className="sr-only" role="status">
          {selectedPhrase && `Clauses highlighting “${selectedPhrase}”`}
        </div>
        {/* Share each pair's heading row so wrapping metadata never offsets the first line of text. */}
        <ul className={cn("grid min-w-0 grid-cols-1", paired && "md:grid-cols-2")} role="list">
          {filteredClauses.map((c, index) => {
            const parts = highlightPhrase(c.clause_text ?? "", selectedPhrase ?? "");
            return (
              <li
                key={c.id}
                className={cn(
                  "min-w-0 wrap-anywhere py-5",
                  paired && "border-t border-border md:row-span-2 md:grid md:grid-rows-subgrid md:odd:pr-6 md:even:border-l md:even:pl-6",
                )}
              >
                <div className="pb-3">
                  <div className="flex items-start justify-between gap-2">
                    <h3 className="flex min-w-0 items-baseline gap-2 text-base leading-snug text-muted-foreground">
                      <span className="shrink-0 text-sm tabular-nums">{c.year ?? "—"}</span>
                      <Parties target={c.target} acquirer={c.acquirer} />
                    </h3>
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon"
                      ref={button => { removeRefs.current[index] = button; }}
                      onClick={() => removeClause(c.id, index)}
                      className="-mt-1.5 size-9 shrink-0 text-muted-foreground"
                      aria-label={removeLabel(c)}
                      title="Remove from compare"
                    >
                      <X aria-hidden="true" />
                    </Button>
                  </div>
                  <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm text-muted-foreground">
                    <MetaLine items={[
                      c.anchor_label && <span className="tabular-nums">Clause {c.anchor_label}</span>,
                      ...c.tax_standard_ids.map((sid) => labelById.get(sid) ?? sid),
                    ]} />
                    {c.context_type === "rep_warranty" && (
                      <Badge variant="warning">Reps & warranties</Badge>
                    )}
                  </div>
                </div>
                <div className="flex max-w-[72ch] flex-col items-start">
                  <p className="flex-1 whitespace-pre-wrap text-base leading-relaxed text-foreground">
                    {parts.map((part, idx) =>
                      part.hit ? <mark key={idx} className="search-hit">{part.text}</mark> : part.text,
                    )}
                  </p>
                  <Button asChild size="sm" variant="link" className="mt-2 gap-1.5 px-0">
                    <Link to={readerHref(c)}>
                      Open agreement
                      <ArrowRight aria-hidden="true" />
                    </Link>
                  </Button>
                </div>
              </li>
            );
          })}
        </ul>
      </section>
    </PageShell>
  );
}
