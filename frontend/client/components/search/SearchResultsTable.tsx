import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, Bookmark, ChevronDown, Copy } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { useCopyToClipboard } from "@/components/ui/copy-button";
import { FlagAsInaccurateButton } from "@/components/FlagAsInaccurateButton";
import { StarButton } from "@/components/StarButton";
import type { ResultsDensity } from "@/components/search/ResultsToolbar";
import { useSavedExcerpts } from "@/hooks/use-saved-excerpts";
import { withExcerpt } from "@/lib/agreement-links";
import type { Favorite } from "@/lib/favorites-api";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { savedSpans } from "@/pages/search/saved-passages";
import { useToast } from "@/hooks/use-toast";
import { formatCompactCurrencyValue, formatEnumValue } from "@/lib/format-utils";
import { splitSearchHeading } from "@/lib/section-heading";
import { cn } from "@/lib/utils";
import type { SearchResult } from "@shared/sections";
import type { TextMatchMode } from "@shared/search";
import { ClampedText, MetaLine, Parties, VerifiedBadge } from "@/pages/search/ResultBits";
import { ResultRow, RowActions } from "@/pages/search/ResultRow";
import {
  collapseTaxonomyPath,
  groupSectionResults,
  type SectionResultGroup,
  type SectionResultItem,
} from "@/pages/search/search-ui";

export interface SearchResultsTableProps {
  searchResults: SearchResult[];
  userId?: string;
  initialExpanded?: ReadonlySet<string>;
  /** 1-based position of the first row (for telemetry and labels). */
  startPosition: number;
  selectedResults: Set<string>;
  onToggleResultSelection: (resultId: string) => void;
  clauseTypePathByStandardId: Record<string, readonly string[]>;
  getAgreementHref: (result: SearchResult) => string;
  onOpenAgreement: (result: SearchResult, position: number) => void;
  density?: ResultsDensity;
  /** Keyword matches to highlight in section text. */
  highlightPattern?: RegExp | null;
  matchMode?: TextMatchMode;
  signInHref: string;
  /** Clause types searched for; a matching type's path is shown first. */
  preferredTypeIds?: readonly string[];
}

function sectionTitleOf(result: SearchResult): string {
  return result.section_title?.trim() || result.article_title?.trim() || "Untitled section";
}

function CopyMenu({ result, href, text }: { result: SearchResult; href: string; text: string }) {
  const { copy } = useCopyToClipboard();
  const { toast } = useToast();
  const run = async (text: string, what: string) => {
    const ok = await copy(text);
    toast(ok ? { title: `${what} copied` } : { title: "Copy failed", variant: "destructive" });
  };
  const absolute = () =>
    typeof window === "undefined" ? href : new URL(href, window.location.origin).toString();
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          variant="ghost"
          size="sm"
          className="h-9 w-9 p-0 text-muted-foreground hover:text-foreground sm:h-8 sm:w-8"
          aria-label={`Copy from ${sectionTitleOf(result)}`}
          title="Copy…"
        >
          <Copy className="h-4 w-4" aria-hidden="true" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="min-w-48">
        {text ? (
          <DropdownMenuItem onSelect={() => void run(text, "Section text")}>Copy section text</DropdownMenuItem>
        ) : null}
        <DropdownMenuItem onSelect={() => void run(absolute(), "Link")}>Copy link</DropdownMenuItem>
        <DropdownMenuItem onSelect={() => void run(result.section_uuid, "Section UUID")}>
          Copy section UUID
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={() => void run(result.agreement_uuid, "Agreement UUID")}>
          Copy agreement UUID
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

interface SectionRowProps {
  item: SectionResultItem;
  saved: readonly Favorite[];
  props: SearchResultsTableProps;
}

function SavedLinks({ saved, href, onOpen }: {
  saved: readonly Favorite[];
  href: string;
  onOpen: () => void;
}) {
  return (
    <Popover>
      <PopoverTrigger asChild>
        <button type="button" aria-label={`View saved excerpts in this section (${saved.length})`}
          className="inline-flex min-h-7 items-center gap-1 rounded text-xs text-vermilion hover:text-primary">
          <Bookmark className="size-4 fill-current" aria-hidden="true" />
          {saved.length > 1 && saved.length}
        </button>
      </PopoverTrigger>
      <PopoverContent align="start" aria-label="Saved in this section" className="max-h-80 w-88 max-w-[90vw] overflow-y-auto p-0">
        <h4 className="border-b px-4 py-3 font-semibold">Saved in this section</h4>
        {saved.map(fav => (
          <Link key={fav.id} to={withExcerpt(href, fav.id)} state={{ readerExcerpt: fav.id }} onClick={onOpen}
            className="block border-b px-4 py-3 text-sm wrap-anywhere last:border-b-0 hover:bg-muted">
            <span className="line-clamp-4">{String(fav.context?.quote ?? "")}</span>
            {fav.note && <span className="mt-1 line-clamp-2 text-muted-foreground">{fav.note}</span>}
            <span className="mt-1 flex items-center gap-1 font-medium text-primary">
              Open passage <ArrowRight className="size-4" aria-hidden="true" />
            </span>
          </Link>
        ))}
      </PopoverContent>
    </Popover>
  );
}

function SectionRow({ item, saved, props }: SectionRowProps) {
  const { result, position, text, redacted, empty } = item;
  const { density = "comfy", highlightPattern, clauseTypePathByStandardId } = props;
  const href = props.getAgreementHref(result);
  const title = sectionTitleOf(result);
  const heading = splitSearchHeading(title);
  const spans = useMemo(() => savedSpans(item, saved), [item, saved]);
  const preferred = props.preferredTypeIds ?? [];
  // The tree path is the richer display; the server's leaf label covers ids
  // the tree doesn't have (or before it loads).
  const serverLabels = result.standard_id_labels ?? {};
  const pathFor = (id: string): readonly string[] | undefined =>
    clauseTypePathByStandardId[id] ?? (serverLabels[id] ? [serverLabels[id]] : undefined);
  const pathId =
    result.standard_id.find((id) => preferred.includes(id) && pathFor(id)) ??
    result.standard_id.find((id) => pathFor(id));
  const path = collapseTaxonomyPath(pathId ? pathFor(pathId) : undefined);
  const extraTypes = result.standard_id.filter((id) => pathFor(id)).length - 1;
  const onOpen = () => props.onOpenAgreement(result, position);

  return (
    <ResultRow
      density={density}
      selected={props.selectedResults.has(result.id)}
      onToggleSelected={() => props.onToggleResultSelection(result.id)}
      selectLabel={`Select ${title} (${result.target || "unknown target"})`}
      bookmark={!redacted && saved.length ? <SavedLinks saved={saved} href={href} onOpen={onOpen} /> : null}
      marginLabel={heading.number}
      className={density === "compact" ? "py-2" : "py-3"}
      title={
        <h3 className={cn("text-lg font-semibold leading-snug tracking-tight", density === "compact" && "text-base/5")}>
          <Link
            to={href}
            aria-label={title}
            onClick={onOpen}
            className="block w-fit max-w-full text-foreground hover:text-primary hover:underline focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
          >
            {heading.title}
          </Link>
        </h3>
      }
      subtitle={
        path.length > 0 ? (
          <span title={path.join(" › ")}>
            {path.join(" › ")}
            {extraTypes > 0 ? ` +${extraTypes} more` : ""}
          </span>
        ) : null
      }
      actions={
        <RowActions
          star={
            <StarButton
              itemType="section"
              itemUuid={result.section_uuid}
              context={{
                agreement_uuid: result.agreement_uuid,
                target: result.target,
                acquirer: result.acquirer,
                article_title: result.article_title,
                section_title: result.section_title,
                standard_id: result.standard_id,
                standard_id_labels: result.standard_id_labels,
                xml: result.xml,
                position,
              }}
              className="shrink-0"
            />
          }
          flag={
            <FlagAsInaccurateButton
              source="search_result"
              agreement_uuid={result.agreement_uuid}
              section_uuid={result.section_uuid}
              className="shrink-0"
            />
          }
          extra={<CopyMenu result={result} href={href} text={redacted ? "" : text} />}
          openHref={href}
          openLabel={`Open ${title} in ${result.target || "the agreement"}`}
          onOpen={onOpen}
        />
      }
    >
      {redacted ? (
        <p className="text-sm text-muted-foreground">
          <Link to={props.signInHref} className="font-medium text-primary hover:underline">
            Sign in
          </Link>{" "}
          to read this section.
        </p>
      ) : empty ? (
        <p className="text-sm text-muted-foreground">No stored text.</p>
      ) : (
        <ClampedText
          text={text}
          pattern={highlightPattern}
          lines={density === "comfy" ? 4 : 3}
          saved={spans}
          expansionKey={`text:${result.id}`}
          initialExpanded={props.initialExpanded?.has(`text:${result.id}`)}
        />
      )}
    </ResultRow>
  );
}

function DealLine({ result }: { result: SearchResult }) {
  const deal = result.metadata ?? {};
  return (
    <div className="mb-1 ml-7 flex items-baseline gap-2 text-[13px] text-muted-foreground result-source">
      <span className="shrink-0 tabular-nums">{result.year}</span>
      <div className="flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-1">
        <MetaLine items={[
          <Parties target={result.target} acquirer={result.acquirer} agreement={result.agreement_uuid} />,
          deal.transaction_price_total != null ? (
            <span className="tabular-nums">{formatCompactCurrencyValue(deal.transaction_price_total)}</span>
          ) : null,
          deal.deal_status ? <span>{formatEnumValue(deal.deal_status)}</span> : null,
          deal.deal_type ? <span>{formatEnumValue(deal.deal_type)}</span> : null,
          result.verified ? <VerifiedBadge /> : null,
        ]} />
      </div>
    </div>
  );
}

const NO_SAVES: readonly Favorite[] = [];

function SectionGroup({ group, props, savedBySection }: {
  group: SectionResultGroup;
  props: SearchResultsTableProps;
  savedBySection: Map<string, Favorite[]>;
}) {
  const [showMore, setShowMore] = useState(() => props.initialExpanded?.has(`more:${group.key}`) ?? false);
  const [showEmpty, setShowEmpty] = useState(() => props.initialExpanded?.has(`empty:${group.key}`) ?? false);
  const first = group.lead?.result ?? group.empty[0]?.result;
  // A heading hit and its first reference make a useful pair at reading density.
  const pair = props.density !== "compact" && props.highlightPattern && group.lead &&
    (!props.matchMode || props.matchMode === "phrase") &&
    sectionTitleOf(group.lead.result).search(props.highlightPattern) !== -1;
  const shown = pair ? 1 : 0;
  const moreCount = Math.max(0, group.more.length - shown);
  const emptyCount = group.empty.length;
  const row = (item: SectionResultItem) => (
    <SectionRow key={item.result.id} item={item} props={props}
      saved={savedBySection.get(`${item.result.agreement_uuid}:${item.result.section_uuid}`) ?? NO_SAVES} />
  );
  return (
    <li className={props.density === "compact" ? "py-3" : "py-4"}>
      {first && <DealLine result={first} />}
      {group.lead && row(group.lead)}
      {group.more.slice(0, showMore ? undefined : shown).map(row)}
      {showEmpty && group.empty.map(row)}
      {(moreCount > 0 || emptyCount > 0) && (
        <div className="ml-7 flex flex-wrap gap-x-4 gap-y-1 text-sm result-more">
          {moreCount > 0 && (
            <button
              type="button"
              onClick={() => setShowMore(prev => !prev)}
              aria-expanded={showMore}
              data-expanded-result={showMore ? `more:${group.key}` : undefined}
              className="inline-flex min-h-9 min-w-0 items-center gap-1 font-medium text-primary hover:underline"
            >
              <ChevronDown className={cn("size-4", !showMore && "-rotate-90")} aria-hidden="true" />
              <span className="shrink-0">{showMore ? "Hide" : "Show"} {moreCount} more {moreCount === 1 ? "section" : "sections"}</span>
              {!showMore && moreCount === 1 && (
                <span className="line-clamp-1 min-w-0 text-left text-muted-foreground">
                  · {sectionTitleOf(group.more[shown].result)}
                </span>
              )}
            </button>
          )}
          {emptyCount > 0 && (
            <button type="button" onClick={() => setShowEmpty(prev => !prev)}
              aria-expanded={showEmpty}
              data-expanded-result={showEmpty ? `empty:${group.key}` : undefined}
              className="min-h-9 text-muted-foreground hover:text-foreground hover:underline">
              {showEmpty
                ? `Hide ${emptyCount === 1 ? "empty section" : "empty sections"}`
                : `${emptyCount} empty ${emptyCount === 1 ? "section" : "sections"} hidden`}
            </button>
          )}
        </div>
      )}
    </li>
  );
}

function SectionResults({ props, saved = NO_SAVES }: { props: SearchResultsTableProps; saved?: readonly Favorite[] }) {
  const { searchResults, startPosition, matchMode = "phrase", highlightPattern } = props;
  const groups = useMemo(
    () => groupSectionResults(searchResults, startPosition, matchMode === "phrase" ? highlightPattern : null),
    [searchResults, startPosition, matchMode, highlightPattern],
  );
  const savedBySection = useMemo(() => {
    const map = new Map<string, Favorite[]>();
    for (const fav of saved) {
      const id = fav.context?.section_uuid;
      if (typeof id !== "string" || typeof fav.context?.quote !== "string") continue;
      const key = `${fav.agreement_uuid}:${id}`;
      const group = map.get(key) ?? [];
      group.push(fav);
      map.set(key, group);
    }
    return map;
  }, [saved]);
  return (
    <ul aria-label="Section results" className="@container/sections divide-y divide-border border-b border-border">
      {groups.map(group => (
        <SectionGroup key={group.key} group={group} props={props} savedBySection={savedBySection} />
      ))}
    </ul>
  );
}

function PersonalResults({ userId, props }: { userId: string; props: SearchResultsTableProps }) {
  const { data } = useSavedExcerpts(userId);
  return <SectionResults props={props} saved={data} />;
}

export function SearchResultsTable(props: SearchResultsTableProps) {
  return props.userId
    ? <PersonalResults userId={props.userId} props={props} />
    : <SectionResults props={props} />;
}
