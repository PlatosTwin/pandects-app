import { useState } from "react";
import type { ReactNode, Ref } from "react";
import { Info, ListTree, MoreHorizontal, Search } from "lucide-react";
import type { Agreement } from "@shared/agreement";
import { StarButton } from "@/components/StarButton";
import { EntityName, hasEntityLink } from "@/components/entity/EntityName";
import { useEntityNames } from "@/hooks/use-entities";
import { ReaderBackLink } from "@/components/reader/ReaderBackLink";
import { findColors, type FindTerm } from "@/components/reader/find-highlight";
import type { ReadingOptions, TermHighlightMode } from "@/components/reader/reader-preferences";
import { Button } from "@/components/ui/button";
import { useCopyToClipboard } from "@/components/ui/copy-button";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { ExternalLink } from "@/components/ui/external-link";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { useToast } from "@/hooks/use-toast";
import { buildAgreementHref, type AgreementOrigin } from "@/lib/agreement-links";
import { cn } from "@/lib/utils";

export type AgreementTextSize = "small" | "medium" | "large";

function keepOptionsOpen(event: Event) {
  event.preventDefault();
}

function isMacPlatform() {
  if (typeof navigator === "undefined") return false;
  return /Mac|iPhone|iPad|iPod/.test(navigator.platform || navigator.userAgent);
}

interface ReaderHeaderProps {
  headerRef: Ref<HTMLElement>;
  agreementUuid: string;
  agreement: Agreement;
  origin: AgreementOrigin | null;
  isMobile: boolean;
  isDesktopContents: boolean;
  title: string;
  acquirerName: string;
  showAcquirer: boolean;
  findOpen: boolean;
  findPanel: ReactNode;
  findButtonRef: Ref<HTMLButtonElement>;
  onToggleFind: () => void;
  /** Terms highlighted while the panel is closed: dots on the phone's Find button, `findTerms` elsewhere. */
  keptTerms: FindTerm[];
  findTerms: ReactNode;
  contentsOpen: boolean;
  contentsButtonRef: Ref<HTMLButtonElement>;
  optionsButtonRef: Ref<HTMLButtonElement>;
  showContentsPanel: boolean;
  onToggleContents: () => void;
  /** Deal details: a popover here on desktop, a sheet (opened from the menu) on phones. */
  details: ReactNode;
  onOpenDetailsSheet: () => void;
  showBodyOnly: boolean;
  onShowBodyOnlyChange: (value: boolean) => void;
  textSize: AgreementTextSize;
  onTextSizeChange: (value: AgreementTextSize) => void;
  readingOptions: ReadingOptions;
  onReadingOptionsChange: (options: ReadingOptions) => void;
  /** Set when the smart-reader index loaded: shows the term menu. */
  hasOverlay: boolean;
  termMode: TermHighlightMode;
  onTermModeChange: (mode: TermHighlightMode) => void;
  breadcrumb: Array<{ id: string; text: string }> | null;
  onJumpToOutline: (id: string) => void;
  matchStrip: ReactNode;
  hasPins: boolean;
  savedExcerpts: ReactNode;
  excerpts: ReactNode;
}

/** The reader's one sticky row: title, find, contents, details, star and the options menu. Find opens below it. */
export function ReaderHeader({
  headerRef,
  agreementUuid,
  agreement,
  origin,
  isMobile,
  isDesktopContents,
  title,
  acquirerName,
  showAcquirer,
  findOpen,
  findPanel,
  findButtonRef,
  onToggleFind,
  keptTerms,
  findTerms,
  contentsOpen,
  contentsButtonRef,
  optionsButtonRef,
  showContentsPanel,
  onToggleContents,
  details,
  onOpenDetailsSheet,
  showBodyOnly,
  onShowBodyOnlyChange,
  textSize,
  onTextSizeChange,
  readingOptions,
  onReadingOptionsChange,
  hasOverlay,
  termMode,
  onTermModeChange,
  breadcrumb,
  onJumpToOutline,
  matchStrip,
  hasPins,
  savedExcerpts,
  excerpts,
}: ReaderHeaderProps) {
  const { toast } = useToast();
  const { copy } = useCopyToClipboard();
  const [detailsOpen, setDetailsOpen] = useState(false);
  // A native title would sit on top of a name's own tooltip.
  const { data: entityNames } = useEntityNames();
  const titleLinked = hasEntityLink(entityNames, "company", title, agreementUuid);
  const acquirerLinked = hasEntityLink(entityNames, "company", acquirerName, agreementUuid);

  // Pins sit beside Contents, which leaves the breadcrumb no room for the terms.
  const columns = showContentsPanel && hasPins;
  const shortcutHint = isMacPlatform() ? "⌘F" : "Ctrl F";
  // On the narrowest phones, slimmer buttons leave room for the agreement's name.
  const iconSizeClass = "size-10 max-w-[44px] max-[359px]:w-8";
  const iconButtonClass = cn(iconSizeClass, "shrink-0 text-muted-foreground hover:text-foreground");
  const labeledButtonClass =
    "h-10 shrink-0 gap-1.5 px-2.5 text-muted-foreground hover:text-foreground";

  return (
    <header
      ref={headerRef}
      className="sticky top-16 z-30 border-b border-border bg-background shadow-raised print:hidden [@media(height<32rem)]:top-0"
    >
      <div className="app-frame">
        <div className="flex h-12 items-center gap-1 max-[359px]:gap-0 sm:h-14 sm:gap-2">
          <ReaderBackLink origin={origin} compact={isMobile} />
          <div className="flex min-w-0 flex-1 items-baseline gap-1.5">
            <h1
              id="agreement-reader-title"
              className="min-w-0 truncate text-base font-semibold tracking-tight text-foreground sm:text-lg"
              title={titleLinked ? undefined : showAcquirer ? `${title}, Acquirer: ${acquirerName}` : title}
            >
              <EntityName kind="company" name={title} agreement={agreementUuid} />
            </h1>
            {showAcquirer ? (
              <span
                className="hidden min-w-0 shrink truncate text-sm text-muted-foreground lg:inline"
                title={acquirerLinked ? undefined : `Acquirer: ${acquirerName}`}
              >
                <span aria-hidden="true">←</span>
                <span className="sr-only">Acquirer:</span>{" "}
                <EntityName kind="company" name={acquirerName} agreement={agreementUuid} />
              </span>
            ) : null}
          </div>

          <Button
            ref={findButtonRef}
            type="button"
            variant="ghost"
            size="sm"
            className={cn(
              isMobile ? iconButtonClass : labeledButtonClass,
              "relative",
              findOpen && "bg-primary/10 text-primary",
            )}
            onClick={onToggleFind}
            onKeyDown={(event) => {
              if (event.key === "Escape" && findOpen) onToggleFind();
            }}
            aria-expanded={findOpen}
            aria-controls={findOpen ? "reader-find" : undefined}
            aria-label={isMobile
              ? "Find in agreement" + (keptTerms.length ? `, ${keptTerms.length} highlighted` : "")
              : undefined}
            aria-keyshortcuts={isMacPlatform() ? "Meta+F" : "Control+F"}
          >
            <Search className="h-4 w-4" aria-hidden="true" />
            {isMobile ? keptTerms.length > 0 && (
              <span aria-hidden="true" className="absolute inset-x-0 bottom-1 flex justify-center gap-0.5">
                {keptTerms.slice(0, 4).map((term) => (
                  <span key={term.id} className={cn("size-1.5 rounded-full", findColors[term.color].dot)} />
                ))}
              </span>
            ) : (
              <>
                Find
                <kbd className="ml-0.5 hidden rounded border border-border bg-muted px-1 font-sans text-[10px] font-medium text-muted-foreground md:inline">
                  {shortcutHint}
                </kbd>
              </>
            )}
          </Button>

          <Button
            ref={contentsButtonRef}
            type="button"
            variant="ghost"
            size="sm"
            className={cn(
              isMobile ? iconButtonClass : labeledButtonClass,
              showContentsPanel && "bg-primary/10 text-primary",
            )}
            onClick={onToggleContents}
            aria-expanded={isDesktopContents ? contentsOpen : undefined}
            aria-haspopup={isDesktopContents ? undefined : "dialog"}
            aria-label="Contents"
          >
            <ListTree className="h-4 w-4" aria-hidden="true" />
            {isMobile ? null : "Contents"}
          </Button>

          {isMobile ? null : (
            <Popover open={detailsOpen} onOpenChange={setDetailsOpen}>
              <PopoverTrigger asChild>
                <Button type="button" variant="ghost" size="sm" className={labeledButtonClass} aria-label="Details">
                  <Info className="h-4 w-4" aria-hidden="true" />
                  Details
                </Button>
              </PopoverTrigger>
              <PopoverContent
                align="end"
                className="max-h-[min(70vh,36rem)] w-[min(24rem,calc(100vw-2rem))] overflow-y-auto"
                aria-label="Deal details"
              >
                {details}
              </PopoverContent>
            </Popover>
          )}

          {savedExcerpts}
          <StarButton
            itemType="agreement"
            itemUuid={agreementUuid}
            context={{
              target: agreement.target,
              acquirer: agreement.acquirer,
              filing_date: agreement.filing_date,
            }}
            className="shrink-0"
            buttonClassName={iconSizeClass}
            showTagSwatches={false}
          />

          <DropdownMenu modal={false}>
            <DropdownMenuTrigger asChild>
              <Button
                ref={optionsButtonRef}
                type="button"
                variant="ghost"
                size="icon"
                className={cn(iconButtonClass, "-mr-2")}
                aria-label="More options"
              >
                <MoreHorizontal aria-hidden="true" />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-52 max-w-[calc(100vw-1rem)]">
              {isMobile ? (
                <>
                  <DropdownMenuItem onSelect={onOpenDetailsSheet}>
                    <Info className="mr-2 h-4 w-4" aria-hidden="true" />
                    Deal details
                  </DropdownMenuItem>
                  <DropdownMenuSeparator />
                </>
              ) : null}
              <DropdownMenuCheckboxItem
                checked={showBodyOnly}
                onCheckedChange={(checked) => onShowBodyOnlyChange(checked === true)}
                onSelect={keepOptionsOpen}
              >
                Show body only
              </DropdownMenuCheckboxItem>
              <DropdownMenuCheckboxItem
                checked={readingOptions.largePeriods}
                onCheckedChange={(checked) =>
                  onReadingOptionsChange({ ...readingOptions, largePeriods: checked === true })
                }
                onSelect={keepOptionsOpen}
              >
                Accent periods
              </DropdownMenuCheckboxItem>
              <DropdownMenuSeparator />
              <DropdownMenuLabel>Text size</DropdownMenuLabel>
              <DropdownMenuRadioGroup
                value={textSize}
                onValueChange={(value) => onTextSizeChange(value as AgreementTextSize)}
              >
                <DropdownMenuRadioItem onSelect={keepOptionsOpen} value="small">Small</DropdownMenuRadioItem>
                <DropdownMenuRadioItem onSelect={keepOptionsOpen} value="medium">Medium</DropdownMenuRadioItem>
                <DropdownMenuRadioItem onSelect={keepOptionsOpen} value="large">Large</DropdownMenuRadioItem>
              </DropdownMenuRadioGroup>
              <DropdownMenuSeparator />
              <DropdownMenuLabel>Parentheticals</DropdownMenuLabel>
              <DropdownMenuRadioGroup
                aria-label="Parentheticals"
                value={readingOptions.parentheticals}
                onValueChange={(value) =>
                  onReadingOptionsChange({
                    ...readingOptions,
                    parentheticals: value as ReadingOptions["parentheticals"],
                  })
                }
              >
                <DropdownMenuRadioItem onSelect={keepOptionsOpen} value="normal">Normal</DropdownMenuRadioItem>
                <DropdownMenuRadioItem onSelect={keepOptionsOpen} value="fade">Fade text</DropdownMenuRadioItem>
                <DropdownMenuRadioItem onSelect={keepOptionsOpen} value="accent">Accent background</DropdownMenuRadioItem>
              </DropdownMenuRadioGroup>
              <DropdownMenuSeparator />
              {hasOverlay ? (
                <>
                  <DropdownMenuLabel>Defined terms</DropdownMenuLabel>
                  <DropdownMenuRadioGroup
                    value={termMode}
                    onValueChange={(value) => onTermModeChange(value as TermHighlightMode)}
                  >
                    <DropdownMenuRadioItem onSelect={keepOptionsOpen} value="distinctive">Underline</DropdownMenuRadioItem>
                    <DropdownMenuRadioItem onSelect={keepOptionsOpen} value="all">
                      Underline all, incl. common words
                    </DropdownMenuRadioItem>
                    <DropdownMenuRadioItem onSelect={keepOptionsOpen} value="off">Off</DropdownMenuRadioItem>
                  </DropdownMenuRadioGroup>
                  <DropdownMenuSeparator />
                </>
              ) : null}
              <DropdownMenuItem
                onSelect={() => {
                  const href = `${window.location.origin}${buildAgreementHref({ agreementUuid })}`;
                  void copy(href).then((ok) =>
                    toast(
                      ok
                        ? { title: "Link copied" }
                        : { title: "Couldn't copy the link", variant: "destructive" },
                    ),
                  );
                }}
              >
                Copy link to agreement
              </DropdownMenuItem>
              {agreement.url ? (
                <DropdownMenuItem asChild>
                  <ExternalLink href={agreement.url} className="flex w-full">
                    View SEC filing
                  </ExternalLink>
                </DropdownMenuItem>
              ) : null}
            </DropdownMenuContent>
          </DropdownMenu>
        </div>

        <div className={cn(columns && "reader-columns items-center")}>
          <div className="min-w-0">
            {hasOverlay || breadcrumb || findTerms ? (
              <div className="-mt-1 hidden h-6 items-start gap-4 md:flex">
                <nav
                  aria-label="Current section"
                  className="min-w-0 flex-1 text-xs text-muted-foreground"
                >
                  <ol className="flex min-w-0 items-center gap-1.5">
                    {(breadcrumb ?? []).map((item, index) => (
                      <li key={item.id} className="flex min-w-0 items-center gap-1.5">
                        {index > 0 ? <span aria-hidden="true">›</span> : null}
                        <button
                          type="button"
                          className="min-w-0 truncate rounded-sm hover:text-foreground hover:underline focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
                          onClick={() => onJumpToOutline(item.id)}
                          aria-current={
                            index === (breadcrumb?.length ?? 0) - 1 ? "location" : undefined
                          }
                        >
                          {item.text}
                        </button>
                      </li>
                    ))}
                  </ol>
                </nav>
                {!columns && findTerms}
              </div>
            ) : null}
            {matchStrip && <div className="flex pb-2">{matchStrip}</div>}
          </div>
          {/* One wrapper in both layouts, so an open excerpt note keeps its state. */}
          <div className={columns ? "min-w-0" : "contents"}>
            {columns && findTerms}
            {excerpts}
          </div>
        </div>
      </div>
      {findOpen && findPanel}
    </header>
  );
}
