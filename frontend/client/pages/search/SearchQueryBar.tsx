import { forwardRef, useId, useLayoutEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { Search as SearchIcon, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { ReferenceLink } from "@/components/ui/reference-link";
import { SegmentedControl } from "@/components/ui/segmented-control";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { NestedCheckboxFilter } from "@/components/search/NestedCheckboxFilter";
import { useHydrated } from "@/hooks/use-hydrated";
import { useIsMobile } from "@/hooks/use-mobile";
import type { ClauseTypeTree } from "@/lib/clause-types";
import { cn } from "@/lib/utils";
import type { SearchMode, TextMatchMode } from "@shared/search";
import { ClauseTypeInfo } from "./ClauseTypeInfo";
import { TEXT_MATCH_MODE_LABELS, validateKeywordQuery, MAX_KEYWORD_CHARS } from "./keyword-query";
import { MODE_NOUNS } from "./search-ui";

const MODE_ORDER: readonly SearchMode[] = ["sections", "transactions", "tax"];

export interface SearchQueryBarProps {
  mode: SearchMode;
  onModeChange: (mode: SearchMode) => void;
  clauseTypes: ClauseTypeTree;
  clauseTypeLabelById: Record<string, string>;
  selectedClauseTypes: string[];
  onToggleClauseType: (id: string) => void;
  onClearClauseTypes: () => void;
  isLoadingTaxonomy: boolean;
  /** The applied keyword (from the URL / last submit). */
  keyword: string;
  draftRevision: number;
  matchMode: TextMatchMode;
  keywordSupported: boolean;
  /** Apply the keyword and match mode and run the search. */
  onSubmit: (keyword: string, matchMode: TextMatchMode) => void;
  isSearching: boolean;
  mobileSummary: string | null;
  onEditingChange: (editing: boolean) => void;
  /** A search has run, so a phone can fold the form away without a new one. */
  canClose: boolean;
}

/**
 * The search query bar: mode switch, the clause-type picker (the primary
 * control), and a keyword field. Facet changes apply on their own; the
 * keyword applies on Enter / Search.
 */
export const SearchQueryBar = forwardRef<HTMLDivElement, SearchQueryBarProps>(function SearchQueryBar(
  {
    mode,
    onModeChange,
    clauseTypes,
    clauseTypeLabelById,
    selectedClauseTypes,
    onToggleClauseType,
    onClearClauseTypes,
    isLoadingTaxonomy,
    keyword,
    draftRevision,
    matchMode,
    keywordSupported,
    onSubmit,
    isSearching,
    mobileSummary,
    onEditingChange,
    canClose,
  },
  ref,
) {
  const inputId = useId();
  const errorId = useId();
  const formId = useId();
  const isMobile = useIsMobile();
  // Before hydration React would erase typed text, and a submit would reload the
  // page without the query. The fields keep their normal look for that moment.
  const hydrated = useHydrated();
  const compact = isMobile && mobileSummary !== null;
  const summaryRef = useRef<HTMLButtonElement>(null);
  const formRef = useRef<HTMLFormElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const moveFocus = useRef(false);
  const [draft, setDraft] = useState(keyword);
  const [draftMatch, setDraftMatch] = useState<TextMatchMode>(matchMode);
  const [error, setError] = useState<string | null>(null);
  const [synced, setSynced] = useState({ keyword, matchMode, draftRevision });
  if (synced.keyword !== keyword || synced.matchMode !== matchMode || synced.draftRevision !== draftRevision) {
    setSynced({ keyword, matchMode, draftRevision });
    setDraft(keyword);
    setDraftMatch(matchMode);
    setError(null);
  }

  const isTax = mode === "tax";
  const clauseLabel = isTax ? "Tax clause type" : "Clause type";
  const clauseNoun = isTax ? "tax clause types" : "clause types";
  // The info panel describes the first selected clause type.
  const infoId = selectedClauseTypes[0] ?? null;

  // Move focus only on Edit or an explicit submit, never on URL hydration or a resize.
  useLayoutEffect(() => {
    if (!moveFocus.current) return;
    moveFocus.current = false;
    if (compact) {
      summaryRef.current?.focus();
    } else {
      const selector = keywordSupported && keyword ? 'input[type="search"]' : '[role="radio"][aria-checked="true"]';
      formRef.current?.scrollIntoView?.({ block: "start" });
      formRef.current?.querySelector<HTMLElement>(selector)?.focus({ preventScroll: true });
    }
  }, [compact, keyword, keywordSupported]);

  const submit = (nextMatch: TextMatchMode = draftMatch) => {
    const trimmed = draft.trim();
    if (keywordSupported && trimmed) {
      const problem = validateKeywordQuery(trimmed, nextMatch);
      setError(problem);
      if (problem) return false;
    } else {
      setError(null);
    }
    onSubmit(keywordSupported ? trimmed : keyword, nextMatch);
    return true;
  };

  const onFormSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (submit()) {
      moveFocus.current = isMobile;
      onEditingChange(false);
    }
  };

  const closable = isMobile && canClose;
  const close = () => {
    setDraft(keyword);
    setDraftMatch(matchMode);
    setError(null);
    moveFocus.current = true;
    onEditingChange(false);
  };

  const onFormKeyDown = (event: KeyboardEvent<HTMLFormElement>) => {
    // An open picker handles its own Escape, and React events pass through its portal.
    if (!closable || event.key !== "Escape" || event.defaultPrevented) return;
    if (!event.currentTarget.contains(event.target as Node)) return;
    // The browser would also clear the search field.
    event.preventDefault();
    close();
  };

  const keywordInput = (
    <div className={cn("@container relative min-w-0 flex-1", keywordSupported ? "basis-full sm:basis-0" : "hidden lg:block")}>
      <SearchIcon
        className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground @max-[12rem]:hidden"
        aria-hidden="true"
      />
      <input
        ref={inputRef}
        id={inputId}
        type="search"
        value={keywordSupported ? draft : ""}
        maxLength={MAX_KEYWORD_CHARS}
        onChange={(event) => {
          setDraft(event.target.value);
          if (error) setError(null);
        }}
        disabled={!hydrated || !keywordSupported}
        placeholder={
          keywordSupported
            ? "Keyword or phrase"
            : "Keyword search isn't available for tax clauses"
        }
        aria-label="Keyword"
        aria-invalid={error ? true : undefined}
        aria-describedby={error ? errorId : undefined}
        className={cn(
          "h-10 w-full rounded-lg border border-input bg-background pl-9 pr-8 text-base text-foreground placeholder:text-muted-foreground focus:outline-hidden focus-visible:ring-2 focus-visible:ring-ring sm:text-sm @max-[12rem]:pl-3 [&::-webkit-search-cancel-button]:hidden",
          !keywordSupported && "disabled:cursor-not-allowed disabled:opacity-60",
          error && "border-destructive",
        )}
      />
      {draft && keywordSupported ? (
        <button
          type="button"
          onClick={(event) => {
            // The button goes away. A mouse click must not open a phone's keyboard or draw a ring.
            if (event.detail === 0) inputRef.current?.focus({ preventScroll: true });
            setDraft("");
            setError(null);
            if (keyword) onSubmit("", draftMatch);
          }}
          className="absolute right-1.5 top-1/2 inline-flex h-7 w-7 -translate-y-1/2 items-center justify-center rounded text-muted-foreground hover:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
          aria-label="Clear keyword"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      ) : null}
    </div>
  );

  return (
    <div
      ref={ref}
      className={cn(
        "z-20 border-b border-border bg-background shadow-raised lg:[position:var(--search-bar-position)] lg:top-16 lg:py-3",
        compact ? "search-summary top-16" : "py-3",
      )}
    >
      <div
        className="app-frame-bleed"
        role={compact ? "search" : undefined}
        aria-labelledby={compact ? "search-page-title" : undefined}
      >
        <h1 className="sr-only" id="search-page-title">
          Search {MODE_NOUNS[mode].many}
        </h1>
        {compact ? (
          <button
            ref={summaryRef}
            type="button"
            aria-expanded="false"
            aria-controls={formId}
            aria-label={`Edit search: ${mobileSummary}`}
            onClick={() => {
              moveFocus.current = true;
              onEditingChange(true);
            }}
            className="flex min-h-11 w-full items-center gap-2.5 rounded-md text-left text-sm font-medium focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
          >
            <SearchIcon className="h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
            <span className="min-w-0 flex-1 truncate">{mobileSummary}</span>
            <span className="text-primary">Edit</span>
          </button>
        ) : null}
        {/* The listener serves Escape from any field of the form. */}
        {/* eslint-disable-next-line jsx-a11y/no-noninteractive-element-interactions */}
        <form
          id={formId}
          ref={formRef}
          role="search"
          aria-labelledby="search-page-title"
          onSubmit={onFormSubmit}
          onKeyDown={onFormKeyDown}
          onFocusCapture={() => onEditingChange(true)}
          onPointerDownCapture={() => onEditingChange(true)}
          hidden={compact}
          className="flex scroll-mt-20 flex-col gap-2 md:flex-row md:flex-wrap md:items-center"
        >
          <SegmentedControl
            aria-label="Search mode"
            value={mode}
            onValueChange={onModeChange}
            className="w-full shrink-0 md:w-auto *:flex-1 md:*:flex-none"
            options={MODE_ORDER.map((value) => ({ value, label: MODE_NOUNS[value].title }))}
          />
          <div className="flex min-w-0 items-center gap-1 md:w-64 lg:w-56 xl:w-72">
            <NestedCheckboxFilter
              label={clauseLabel}
              placeholder={`Choose ${clauseNoun}`}
              taxonomyHref={isTax ? "/taxonomy?tab=tax" : "/taxonomy"}
              noun={clauseNoun}
              data={clauseTypes}
              selectedValues={selectedClauseTypes}
              onToggle={onToggleClauseType}
              onClear={onClearClauseTypes}
              labelById={clauseTypeLabelById}
              isLoading={isLoadingTaxonomy}
              className="min-w-0 flex-1"
              triggerClassName={selectedClauseTypes.length > 0 ? "border-primary/50 bg-primary/5" : undefined}
            />
            {infoId ? (
              <ClauseTypeInfo
                key={`${mode}:${infoId}`}
                kind={isTax ? "tax" : "main"}
                standardId={infoId}
                label={clauseTypeLabelById[infoId] ?? clauseLabel}
              />
            ) : (
              <Tooltip>
                <TooltipTrigger asChild>
                  <ReferenceLink
                    to={isTax ? "/taxonomy?tab=tax" : "/taxonomy"}
                    hideIcon
                    className="tooltip-help-trigger shrink-0"
                    aria-label="About the clause taxonomy (opens the Taxonomy page in a new tab)"
                  >
                    ?
                  </ReferenceLink>
                </TooltipTrigger>
                <TooltipContent side="bottom" className="max-w-[220px] text-xs">
                  How clause types are defined. Opens the Taxonomy page in a new tab.
                </TooltipContent>
              </Tooltip>
            )}
          </div>
          {/* Wrap before the keyword field shrinks to just its icons and padding. */}
          <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2 sm:flex-nowrap md:basis-full lg:basis-[24rem]">
            {keywordInput}
            {keywordSupported ? (
              <Select
                value={draftMatch}
                onValueChange={(value) => {
                  const next = value as TextMatchMode;
                  setDraftMatch(next);
                  if (keyword || draft.trim()) submit(next);
                }}
              >
                <SelectTrigger className="h-10 flex-1 text-sm sm:w-34 sm:flex-none sm:shrink-0" aria-label="Keyword match">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {(Object.keys(TEXT_MATCH_MODE_LABELS) as TextMatchMode[]).map((value) => (
                    <SelectItem key={value} value={value}>
                      {TEXT_MATCH_MODE_LABELS[value]}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            ) : null}
            <Button
              type="submit"
              disabled={!hydrated}
              className={cn("h-10 shrink-0 gap-2 disabled:opacity-100", keywordSupported ? "w-10 px-0 sm:w-auto sm:px-4" : "w-full max-md:flex-1 lg:w-auto")}
              aria-label="Search"
              aria-describedby="search-results-status"
            >
              {isSearching ? (
                <span
                  className="h-4 w-4 animate-spin rounded-full border-2 border-primary-foreground border-t-transparent"
                  aria-hidden="true"
                />
              ) : (
                <SearchIcon className="h-4 w-4 sm:hidden" aria-hidden="true" />
              )}
              <span className={keywordSupported ? "hidden sm:inline" : undefined}>Search</span>
            </Button>
            {closable ? (
              <Button type="button" variant="ghost" className="h-10 shrink-0 px-2" onClick={close}>
                Close
              </Button>
            ) : null}
          </div>
        </form>
        {error && !compact ? (
          <p id={errorId} role="alert" className="mt-1.5 text-sm text-destructive">
            {error}
          </p>
        ) : null}
      </div>
    </div>
  );
});
