import { useState } from "react";
import type { ReactNode, Ref } from "react";
import { Info, ListTree, MoreHorizontal, Search } from "lucide-react";
import type { Agreement } from "@shared/agreement";
import { StarButton } from "@/components/StarButton";
import { ReaderBackLink } from "@/components/reader/ReaderBackLink";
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
  multipleTerms: boolean;
  findBar: ReactNode;
  findButtonRef: Ref<HTMLButtonElement>;
  onOpenFind: () => void;
  contentsOpen: boolean;
  contentsButtonRef: Ref<HTMLButtonElement>;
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

/** The reader's one sticky row: title, find, contents, details, star and the options menu. */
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
  multipleTerms,
  findBar,
  findButtonRef,
  onOpenFind,
  contentsOpen,
  contentsButtonRef,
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
  const findOnly = findOpen && !isDesktopContents;

  const shortcutHint = isMacPlatform() ? "⌘F" : "Ctrl F";
  const iconButtonClass = "size-10 max-w-[44px] shrink-0 text-muted-foreground hover:text-foreground";
  const labeledButtonClass =
    "h-10 shrink-0 gap-1.5 px-2.5 text-muted-foreground hover:text-foreground";

  return (
    <header
      ref={headerRef}
      className="sticky top-16 z-30 border-b border-border bg-background shadow-raised print:hidden [@media(height<32rem)]:top-0"
    >
      <div className="app-frame">
        <div className={cn("flex items-center gap-1 sm:gap-2", findOpen ? "min-h-12 py-1 sm:min-h-14" : "h-12 sm:h-14")}>
          {!findOnly && <ReaderBackLink origin={origin} compact={isMobile || findOpen} />}
          <div className={findOnly || multipleTerms ? "sr-only" : "flex min-w-0 flex-1 items-baseline gap-1.5"}>
            <h1
              id="agreement-reader-title"
              className="min-w-0 truncate text-base font-semibold tracking-tight text-foreground sm:text-lg"
              title={showAcquirer ? `${title}, Acquirer: ${acquirerName}` : title}
            >
              {title}
            </h1>
            {showAcquirer && !findOpen ? (
              <span
                className="hidden min-w-0 shrink truncate text-sm text-muted-foreground lg:inline"
                title={`Acquirer: ${acquirerName}`}
              >
                <span aria-hidden="true">←</span>
                <span className="sr-only">Acquirer:</span>{" "}
                {acquirerName}
              </span>
            ) : null}
          </div>

          {findOpen ? (
            findBar
          ) : (
            <Button
              ref={findButtonRef}
              type="button"
              variant="ghost"
              size="sm"
              className={isMobile ? iconButtonClass : labeledButtonClass}
              onClick={onOpenFind}
              aria-label={isMobile ? "Find in agreement" : undefined}
              aria-keyshortcuts={isMacPlatform() ? "Meta+F" : "Control+F"}
            >
              <Search className="h-4 w-4" aria-hidden="true" />
              {isMobile ? null : (
                <>
                  Find
                  <kbd className="ml-0.5 hidden rounded border border-border bg-muted px-1 font-sans text-[10px] font-medium text-muted-foreground md:inline">
                    {shortcutHint}
                  </kbd>
                </>
              )}
            </Button>
          )}

          <div hidden={findOnly} className={findOnly ? undefined : "contents"}>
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
              {isMobile ? null : <span className={findOpen ? "reader-find-tool-label" : undefined}>Contents</span>}
            </Button>

            {isMobile ? null : (
              <Popover open={detailsOpen} onOpenChange={setDetailsOpen}>
                <PopoverTrigger asChild>
                  <Button type="button" variant="ghost" size="sm" className={labeledButtonClass} aria-label="Details">
                    <Info className="h-4 w-4" aria-hidden="true" />
                    <span className={findOpen ? "reader-find-tool-label" : undefined}>Details</span>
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
              buttonClassName="size-10 max-w-[44px]"
              showTagSwatches={false}
            />

            <DropdownMenu modal={false}>
              <DropdownMenuTrigger asChild>
                <Button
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
        </div>

        <div className={cn(showContentsPanel && hasPins && "reader-columns items-center")}>
          <div className="min-w-0">
            {hasOverlay || breadcrumb ? (
              <nav
                aria-label="Current section"
                className="-mt-1 hidden h-6 min-w-0 text-xs text-muted-foreground md:block"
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
            ) : null}
            {matchStrip && <div className="flex pb-2">{matchStrip}</div>}
          </div>
          {excerpts}
        </div>
      </div>
    </header>
  );
}
