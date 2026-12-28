import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, ChevronDown, Copy } from "lucide-react";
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
  /** Lead rows show deal context; follow-on rows from the same deal skip it. */
  variant: "lead" | "follow";
  props: SearchResultsTableProps;
}

function SectionRow({ item, variant, props }: SectionRowProps) {
  const { result, position, text, redacted, empty } = item;
  const { density = "comfy", highlightPattern, clauseTypePathByStandardId } = props;
  const href = props.getAgreementHref(result);
  const title = sectionTitleOf(result);
  const heading = splitSearchHeading(title);
  const deal = result.metadata ?? {};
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

  const meta =
    variant === "lead" ? (
      <MetaLine
        items={[
          result.year ? <span className="tabular-nums">{result.year}</span> : null,
          <Parties target={result.target} acquirer={result.acquirer} />,
          deal.transaction_price_total != null ? (
            <span className="tabular-nums">{formatCompactCurrencyValue(deal.transaction_price_total)}</span>
          ) : null,
          deal.deal_status ? <span>{formatEnumValue(deal.deal_status)}</span> : null,
          deal.deal_type ? <span>{formatEnumValue(deal.deal_type)}</span> : null,
          result.verified ? <VerifiedBadge /> : null,
        ]}
      />
    ) : (
      <span className="text-xs">Same deal · {result.article_title?.trim() || "Section"}</span>
    );

  return (
    <ResultRow
      density={density}
      selected={props.selectedResults.has(result.id)}
      onToggleSelected={() => props.onToggleResultSelection(result.id)}
      selectLabel={`Select ${title} (${result.target || "unknown target"})`}
      meta={meta}
      marginLabel={heading.number}
      className={density === "compact" ? undefined : variant === "lead" ? "py-6" : "py-4"}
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
          lines={variant === "lead" && density === "comfy" ? 6 : 3}
        />
      )}
    </ResultRow>
  );
}

function HeadingMatch({ item, props }: { item: SectionResultItem; props: SearchResultsTableProps }) {
  const { result, position } = item;
  const heading = splitSearchHeading(sectionTitleOf(result));
  return (
    <div className="ml-8 border-t border-border/60 pt-3 sm:ml-7">
      <div className="text-xs text-muted-foreground">Heading match in this agreement</div>
      <Link
        className="group grid min-h-11 items-center py-2 text-sm font-medium text-primary hover:underline focus-visible:ring-2 focus-visible:ring-ring @2xl/sections:grid-cols-[4.5rem_minmax(0,1fr)]"
        aria-label={sectionTitleOf(result)}
        to={props.getAgreementHref(result)}
        onClick={() => props.onOpenAgreement(result, position)}
      >
        {heading.number ? (
          <span className="wrap-anywhere text-muted-foreground tabular-nums @2xl/sections:pr-3">{heading.number}</span>
        ) : null}
        <span className="flex min-w-0 items-center gap-2 wrap-anywhere @2xl/sections:col-start-2">
          {heading.title}
          <ArrowRight className="ml-auto h-4 w-4 shrink-0 motion-safe:transition-transform motion-safe:group-hover:translate-x-0.5" aria-hidden="true" />
        </span>
      </Link>
    </div>
  );
}

function SectionGroup({ group, props }: { group: SectionResultGroup; props: SearchResultsTableProps }) {
  const [showMore, setShowMore] = useState(() => props.initialExpanded?.has(`more:${group.key}`) ?? false);
  const [showEmpty, setShowEmpty] = useState(() => props.initialExpanded?.has(`empty:${group.key}`) ?? false);
  const first = group.lead?.result ?? group.empty[0]?.result;
  const moreCount = group.more.length;
  const emptyCount = group.empty.length;
  // Link straight to a matching caption without changing result order or positions.
  const { highlightPattern: pattern, matchMode = "phrase" } = props;
  const matchesHeading = (item: SectionResultItem) =>
    pattern && item.result.section_title && item.result.section_title.search(pattern) !== -1;
  const shortcut = !showMore && matchMode === "phrase" && pattern && group.lead && !matchesHeading(group.lead)
    ? group.more.find(matchesHeading)
    : null;

  const toggles = (
    <div className="flex flex-wrap gap-x-4 gap-y-1 pb-3 pl-8 text-sm sm:pl-7">
      {moreCount > 0 ? (
        <button
          type="button"
          onClick={() => setShowMore((prev) => !prev)}
          aria-expanded={showMore}
          data-expanded-result={showMore ? `more:${group.key}` : undefined}
          className="inline-flex items-center gap-1 font-medium text-primary hover:underline focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
        >
          <ChevronDown className={cn("h-4 w-4 transition-transform", !showMore && "-rotate-90")} aria-hidden="true" />
          {showMore
            ? `Hide ${moreCount} more ${moreCount === 1 ? "section" : "sections"}`
            : shortcut
              ? `Show all ${moreCount + 1} matching sections`
              : `+${moreCount} more ${moreCount === 1 ? "section" : "sections"} from this deal`}
        </button>
      ) : null}
      {emptyCount > 0 ? (
        <button
          type="button"
          onClick={() => setShowEmpty((prev) => !prev)}
          aria-expanded={showEmpty}
          data-expanded-result={showEmpty ? `empty:${group.key}` : undefined}
          className="text-muted-foreground hover:text-foreground hover:underline focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
        >
          {showEmpty
            ? `Hide ${emptyCount === 1 ? "empty section" : "empty sections"}`
            : `${emptyCount} empty ${emptyCount === 1 ? "section" : "sections"} hidden`}
        </button>
      ) : null}
    </div>
  );

  return (
    <li>
      {group.lead ? (
        <SectionRow item={group.lead} variant="lead" props={props} />
      ) : first ? (
        <div className="flex flex-wrap items-center gap-x-1.5 py-2.5 pl-8 text-sm text-muted-foreground sm:pl-7">
          <MetaLine
            items={[
              first.year ? <span className="tabular-nums">{first.year}</span> : null,
              <Parties target={first.target} acquirer={first.acquirer} />,
            ]}
          />
        </div>
      ) : null}
      {shortcut ? <HeadingMatch item={shortcut} props={props} /> : null}
      {moreCount > 0 || emptyCount > 0 ? toggles : null}
      {showMore || showEmpty ? (
        <ul className="mb-3 divide-y divide-border border-t border-border">
          {showMore
            ? group.more.map((item) => (
                <li key={item.result.id}>
                  <SectionRow item={item} variant="follow" props={props} />
                </li>
              ))
            : null}
          {showEmpty
            ? group.empty.map((item) => (
                <li key={item.result.id}>
                  <SectionRow item={item} variant="follow" props={props} />
                </li>
              ))
            : null}
        </ul>
      ) : null}
    </li>
  );
}

/** Section results: one group per run of hits from the same deal. */
export function SearchResultsTable(props: SearchResultsTableProps) {
  const { searchResults, startPosition } = props;
  const groups = useMemo(
    () => groupSectionResults(searchResults, startPosition),
    [searchResults, startPosition],
  );
  return (
    <ul aria-label="Section results" className="@container/sections divide-y divide-border border-b border-border">
      {groups.map((group) => (
        <SectionGroup key={group.key} group={group} props={props} />
      ))}
    </ul>
  );
}
