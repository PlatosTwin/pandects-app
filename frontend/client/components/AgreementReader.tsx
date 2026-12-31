import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  useTransition,
} from "react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { ArrowLeft } from "lucide-react";
import { useAgreementQuery, useAgreementSections, useReaderIndex } from "@/hooks/use-agreement";
import { useAuth } from "@/hooks/use-auth";
import { useIsMobile } from "@/hooks/use-mobile";
import { useScrollSpy } from "@/hooks/use-scroll-spy";
import { useFavorites } from "@/contexts/FavoritesContext";
import { XMLRenderer } from "@/components/XMLRenderer";
import { ErrorState } from "@/components/StateMessage";
import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetTitle,
} from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import { FindPanel } from "@/components/reader/FindPanel";
import { FindTerms } from "@/components/reader/FindTerms";
import { MatchStrip } from "@/components/reader/MatchStrip";
import { ReaderContents } from "@/components/reader/ReaderContents";
import { ReaderExcerpts } from "@/components/reader/ReaderExcerpts";
import { ReaderSavedExcerpts } from "@/components/reader/ReaderSavedExcerpts";
import { ReaderHeader } from "@/components/reader/ReaderHeader";
import { ReaderDetails } from "@/components/reader/ReaderDetails";
import { ReaderContentsPanel } from "@/components/reader/ReaderContentsPanel";
import { ReaderFacts } from "@/components/reader/ReaderFacts";
import { dealName } from "@/lib/agreement-page";
import { servedPage } from "@/lib/served-page";
import { ApiError } from "@/lib/api/client";
import { AboutAgreement } from "@/components/reader/AboutAgreement";
import { ReaderSkeleton, ServedAgreement } from "@/components/reader/ReaderSkeleton";
import { dealMetadata } from "@/components/reader/deal-facts";
import { useTransactionChart } from "@/hooks/use-transaction-chart";
import { isTransactionChartsEnabled, transactionStructureHref } from "@/lib/transaction-charts";
import { SectionActions } from "@/components/reader/SectionActions";
import {
  readContentsOpen,
  readReadingOptions,
  readTermHighlightMode,
  readTextSize,
  writeContentsOpen,
  writeReadingOptions,
  writeTermHighlightMode,
  writeTextSize,
  type AgreementTextSize,
  type TermHighlightMode,
  type ReadingOptions,
} from "@/components/reader/reader-preferences";
import { ReaderOverlayLayer } from "@/components/reader/ReaderOverlayLayer";
import type { ReaderOverlay } from "@/lib/reader-index";
import { extractSectionPlainText, sectionShortLabel } from "@/components/reader/section-text";
import { useOutlineNav } from "@/components/reader/use-outline-nav";
import { useExcerptPins } from "@/components/reader/use-excerpt-pins";
import { useReaderFind } from "@/components/reader/use-reader-find";
import { useReaderHistory } from "@/components/reader/use-reader-history";
import { agreementTitle } from "@/lib/agreement-page";
import { usePageTitle } from "@/hooks/use-page-title";
import { decodeXmlEntities } from "@/lib/text-utils";
import { useKeepPlace } from "@/components/reader/use-keep-place";
import { useReaderJump, type JumpOptions } from "@/components/reader/use-reader-jump";
import { useSearchMatches } from "@/components/reader/use-search-matches";
import type { ServedPlace } from "@/components/reader/served-place";
import { useSectionTypeFilter } from "@/components/reader/use-section-type-filter";
import { useStickyBottom } from "@/components/reader/use-sticky-bottom";
import { useMediaQuery } from "@/hooks/use-media-query";
import { useReaderMatches } from "@/components/reader/use-reader-data";
import { parseAgreementOrigin } from "@/lib/agreement-links";
import { cn } from "@/lib/utils";

interface AgreementReaderProps {
  agreementUuid: string;
  focusSectionUuid?: string | null;
  /** The link names a section, but not by an id. */
  focusDamaged?: boolean;
  /** The `from` query param: app path the reader was opened from (see lib/agreement-links). */
  backTo?: string | null;
}

const DESKTOP_CONTENTS_QUERY = "(min-width: 1024px)";

export function AgreementReader({
  agreementUuid,
  focusSectionUuid: requestedFocus,
  focusDamaged = false,
  backTo,
}: AgreementReaderProps) {
  const focusSectionUuid = requestedFocus?.trim().toLowerCase();
  // With a focus section the API redacts around it (focus + neighbors), so
  // each (uuid, focus) pair is its own cached query.
  const {
    agreement,
    isLoading,
    query: agreementQuery,
  } = useAgreementQuery(agreementUuid, focusSectionUuid);
  const { sections: sectionIndex, error: sectionIndexError } =
    useAgreementSections(agreementUuid);

  const origin = useMemo(() => parseAgreementOrigin(backTo), [backTo]);
  const matchesQuery = useReaderMatches(origin, agreementUuid);
  const isMobile = useIsMobile();
  const noHover = useMediaQuery("(hover: none)");
  const useActionMenu = isMobile || noHover;
  const isDesktopContents = useMediaQuery(DESKTOP_CONTENTS_QUERY);
  const { user } = useAuth();
  const pins = useExcerptPins(user?.id, agreementUuid);
  const { ensureLoaded } = useFavorites();

  const [contentsOpen, setContentsOpenState] = useState(readContentsOpen);
  const [tocSheetOpen, setTocSheetOpen] = useState(false);
  const [detailsSheetOpen, setDetailsSheetOpen] = useState(false);
  const [showBodyOnly, setShowBodyOnly] = useState(false);
  const [textSize, setTextSize] = useState<AgreementTextSize>(readTextSize);
  const [readingOptions, setReadingOptions] = useState<ReadingOptions>(readReadingOptions);
  const [currentMatchUuid, setCurrentMatchUuid] = useState<string | null>(
    focusSectionUuid ?? null,
  );
  const [matchStripOpen, setMatchStripOpen] = useState(true);
  // Off by default: the query only runs when structure charts are switched on.
  const [structureChartsEnabled] = useState(isTransactionChartsEnabled);
  const structureChart = useTransactionChart(agreementUuid, structureChartsEnabled);
  const [termMode, setTermModeState] = useState<TermHighlightMode>(readTermHighlightMode);
  const [overlay, setOverlay] = useState<ReaderOverlay | null>(null);
  const readerIndex = useReaderIndex(agreementUuid, focusSectionUuid);
  // The document renders in a transition so a 500-section agreement doesn't
  // freeze the header while it mounts; the skeleton stays up meanwhile.
  const [renderedXml, setRenderedXml] = useState<string | null>(null);
  const [, startDocTransition] = useTransition();

  const headerRef = useRef<HTMLElement>(null);
  const contentsButtonRef = useRef<HTMLButtonElement>(null);
  const optionsButtonRef = useRef<HTMLButtonElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const matchDockRef = useRef<HTMLDivElement>(null);
  const findPanelRef = useRef<HTMLDivElement>(null);
  const servedPlaceRef = useRef<ServedPlace | null>(null);

  const xml = agreement?.xml ?? null;
  const docReady = xml !== null && renderedXml === xml;
  // The page nginx served stays until the text can take its place in one step.
  const showsServed = xml !== null && !docReady && servedPage(`/agreements/${agreementUuid}`) !== null;

  useEffect(() => {
    if (xml === null) return;
    startDocTransition(() => setRenderedXml(xml));
  }, [xml]);

  const setTermMode = useCallback((mode: TermHighlightMode) => {
    setTermModeState(mode);
    writeTermHighlightMode(mode);
  }, []);

  const setContentsOpen = useCallback((open: boolean) => {
    setContentsOpenState(open);
    writeContentsOpen(open);
  }, []);

  const { stickyBottom, measureBottom } = useStickyBottom(headerRef, showsServed ? null : agreement);

  // ---- Find in agreement ----------------------------------------------------
  const {
    findOpen,
    textFindOpen,
    textTop,
    find,
    openFind,
    closeFind,
    editTerm,
    keptTerms,
    findInputRef,
    findButtonRef,
  } = useReaderFind({
    containerRef: contentRef,
    matchDockRef,
    panelRef: findPanelRef,
    topOffset: stickyBottom,
    contentKey: docReady ? renderedXml : null,
  });

  const { activeId: spyActiveId, notifyJump } = useScrollSpy({
    containerRef: contentRef,
    topOffset: textTop,
    contentKey: docReady ? renderedXml : null,
    enabled: docReady,
  });

  usePageTitle(agreement && agreementTitle(agreement));

  // ---- Document indexes ----------------------------------------------------
  // Batch-load section favorites once so starred sections show their star
  // without each heading asking separately.
  useEffect(() => {
    if (!user || sectionIndex.length === 0) return;
    ensureLoaded(
      "section",
      sectionIndex.map((item) => item.section_uuid),
    );
  }, [ensureLoaded, sectionIndex, user]);

  // ---- Matches from the originating search ---------------------------------
  const { docSections, matchedUuids, matchedSet, searchPattern, definitions, focusMissing } =
    useSearchMatches(xml, matchesQuery.data, focusSectionUuid, origin, agreementUuid, sectionIndex);
  const { sectionType, setSectionType, sectionTypeOptions, visibleSectionUuids } =
    useSectionTypeFilter(sectionIndex, docSections);
  const focusReady = !!focusSectionUuid && docSections.has(focusSectionUuid);
  const currentMatchIndex = currentMatchUuid ? matchedUuids.indexOf(currentMatchUuid) : -1;

  // ---- Jumping and history ------------------------------------------------
  const closeTocSheet = useCallback(() => setTocSheetOpen(false), []);
  const showWholeDocument = useCallback(() => setShowBodyOnly(false), []);
  const {
    jumpingUuid,
    setJumpingUuid,
    revealRequest,
    scrollToSection,
    scrollToExcerpt,
    scrollToTextAnchor,
    jumpToOutline,
    restorePosition,
    currentPosition,
    scrollToAnchor,
    claimFocus,
    holdsFocus,
  } = useReaderJump({
    contentRef,
    measureBottom,
    matchDockRef,
    findPanelRef,
    overlay,
    notifyJump,
    onJump: closeTocSheet,
    showWholeDocument,
    initialJumpingUuid: focusSectionUuid ?? null,
  });
  const { historyState, requestedExcerpt, restoredPositionRef, followOutline, followXref, followDefinition, goBack } = useReaderHistory({
    overlay,
    docReady,
    focusSectionUuid,
    focusMissing: focusMissing || focusDamaged,
    jumpToOutline,
    scrollToTextAnchor,
    restorePosition,
    currentPosition,
    holdsFocus,
    servedPlaceRef,
  });

  const holdPlace = useKeepPlace({ contentRef, measureBottom, docReady, showBodyOnly, textSize, servedPlaceRef });

  // A new focus (e.g. a pasted section link within the same agreement)
  // becomes the current match.
  const [previousFocus, setPreviousFocus] = useState(focusSectionUuid);
  if (previousFocus !== focusSectionUuid) {
    setPreviousFocus(focusSectionUuid);
    setCurrentMatchUuid(focusSectionUuid ?? null);
    setJumpingUuid(focusSectionUuid ?? null);
    setMatchStripOpen(true);
  }

  // Deep link / arrival from search: jump once the document has rendered.
  useEffect(() => {
    if (!focusSectionUuid || !docReady) return;
    const frame = window.requestAnimationFrame(() => {
      if (!focusReady || restoredPositionRef.current) {
        setJumpingUuid(null);
        return;
      }
      scrollToSection(focusSectionUuid, { instant: true, preferHit: true, focus: "idle" });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [docReady, focusReady, focusSectionUuid, restoredPositionRef, scrollToSection, searchPattern, setJumpingUuid]);

  const goToMatch = useCallback(
    (index: number) => {
      if (matchedUuids.length === 0) return;
      const wrapped = (index + matchedUuids.length) % matchedUuids.length;
      const uuid = matchedUuids[wrapped];
      setCurrentMatchUuid(uuid);
      scrollToSection(uuid, { preferHit: true, focus: "keep" });
    },
    [matchedUuids, scrollToSection],
  );

  // ---- Section actions ------------------------------------------------------
  const target = agreement?.target ?? null;
  const acquirer = agreement?.acquirer ?? null;
  const year = agreement?.filing_date?.slice(0, 4) ?? agreement?.year;
  const referenceTitle = (dealName({ target, acquirer }) || "Agreement") + (year ? ` (${year})` : "");
  const renderSectionActions = useCallback(
    (section: { uuid: string; title: string }): ReactNode => (
      <SectionActions
        agreementUuid={agreementUuid}
        sectionUuid={section.uuid}
        title={section.title}
        referenceTitle={referenceTitle}
        getText={() => (xml ? extractSectionPlainText(xml, section.uuid) : null) ?? section.title}
        starContext={{
          agreement_uuid: agreementUuid,
          target,
          acquirer,
          section_title: section.title,
        }}
        isMobile={useActionMenu}
      />
    ),
    [acquirer, agreementUuid, referenceTitle, useActionMenu, target, xml],
  );

  // ---- Panels ----------------------------------------------------------------
  const showContentsPanel = isDesktopContents && contentsOpen;

  const { breadcrumb, subsectionsFor } = useOutlineNav(overlay, spyActiveId);
  const toggleContents = () => {
    if (isDesktopContents) setContentsOpen(!contentsOpen);
    else setTocSheetOpen(true);
  };
  const focusContentsButton = () => contentsButtonRef.current?.focus({ preventScroll: true });

  // ---- Render ----------------------------------------------------------------
  if ((isLoading && !agreement) || showsServed) {
    return <ReaderSkeleton agreementUuid={agreementUuid} placeRef={servedPlaceRef} />;
  }

  // A failed refresh leaves the text that is already open.
  if (!agreement) {
    const missing = agreementQuery.error instanceof ApiError && agreementQuery.error.status === 404;
    const served = missing ? null : servedPage(`/agreements/${agreementUuid}`);
    if (served) return <ServedAgreement html={served.html} placeRef={servedPlaceRef} onRetry={() => void agreementQuery.refetch()} />;
    return (
      <div className="mx-auto max-w-2xl px-4 py-10 sm:px-6 lg:px-8">
        <ErrorState
          // The query's own error keeps its status, so a missing agreement
          // reads as "not found" and an outage as retryable.
          error={agreementQuery.error}
          title="Agreement unavailable"
          onRetry={() => void agreementQuery.refetch()}
          action={
            <Button asChild variant="outline" size="sm">
              <Link to={origin?.href ?? "/search"}>
                {origin?.label ?? "Go to Search"}
              </Link>
            </Button>
          }
        />
      </div>
    );
  }

  const targetName = agreement.target?.trim() || "";
  const acquirerName = agreement.acquirer?.trim() || "";
  const title = targetName || acquirerName || "Agreement";
  const showAcquirer = Boolean(targetName && acquirerName);

  const agreementTextSizeClass =
    textSize === "small"
      ? "text-sm"
      : textSize === "large"
        ? "text-lg"
        : "text-base";

  const currentMatchTitle = currentMatchUuid
    ? docSections.get(currentMatchUuid)?.title
    : undefined;
  const matchTotal = matchedUuids.length;
  const moreMatches = matchesQuery.data?.hasMore;
  const firstPage = matchesQuery.isLoading || matchesQuery.isLoadingError;
  const showMatchStrip = matchStripOpen && (firstPage || matchTotal > 0 || matchesQuery.hasNextPage);
  const matchStrip = showMatchStrip ? (
    <MatchStrip
      label={
        currentMatchIndex >= 0
          ? sectionShortLabel(currentMatchTitle)
          : `${matchTotal}${moreMatches ? "+" : ""} ${matchTotal === 1 && !moreMatches ? "section" : "sections"}`
      }
      index={currentMatchIndex}
      total={matchTotal}
      hasMore={moreMatches}
      load={firstPage || matchesQuery.hasNextPage ? {
        firstPage,
        pending: matchesQuery.isLoading || matchesQuery.isFetchingNextPage,
        failed: matchesQuery.isLoadingError || matchesQuery.isFetchNextPageError,
        request: () => void (firstPage ? matchesQuery.refetch() : matchesQuery.fetchNextPage()),
      } : undefined}
      onPrevious={() => goToMatch(currentMatchIndex <= 0 ? -1 : currentMatchIndex - 1)}
      onNext={() => goToMatch(currentMatchIndex + 1)}
      onDismiss={() => setMatchStripOpen(false)}
      backHref={
        origin && (origin.kind === "search" || origin.kind === "comparison")
          ? origin.href
          : null
      }
      jumping={jumpingUuid !== null && jumpingUuid === currentMatchUuid}
    />
  ) : null;

  // Reserve the trail while the richer index loads. The XML alone is
  // enough to show the current heading and keep the jump offset stable.
  const currentHeading = spyActiveId && docSections.get(spyActiveId)?.title;
  const headingTrail = spyActiveId && currentHeading
    ? [{ id: spyActiveId, text: decodeXmlEntities(currentHeading) }]
    : [];

  // The passage that a link names waits for a place the reader has gone to already.
  const yieldsToPlace = (options?: JumpOptions) => options?.focus === "idle" && restoredPositionRef.current;
  const goToExcerpt: typeof scrollToExcerpt = (location, section, quote, options) => {
    if (section && matchedSet.has(section)) setCurrentMatchUuid(section);
    scrollToExcerpt(location, section, quote, options);
  };

  const contents = (
    <ReaderContents
      xmlContent={agreement.xml}
      definitions={definitions}
      showBodyOnly={showBodyOnly}
      activeItemId={spyActiveId}
      targetSectionUuid={currentMatchUuid ?? undefined}
      onSectionClick={(uuid) => {
        if (matchedSet.has(uuid)) setCurrentMatchUuid(uuid);
        scrollToSection(uuid);
      }}
      onAnchorClick={scrollToAnchor}
      sectionTypeOptions={sectionTypeOptions}
      sectionType={sectionType}
      onSectionTypeChange={setSectionType}
      visibleSectionUuids={visibleSectionUuids}
      matchedSectionUuids={matchedSet}
      sectionIndexError={sectionIndexError}
      subsectionsFor={overlay ? subsectionsFor : undefined}
      onSubsectionClick={(id) => jumpToOutline(id)}
    />
  );

  const details = (
    <ReaderDetails
      metadata={dealMetadata(agreement)}
      filingUrl={agreement.url ?? null}
      structureHref={
        structureChart.data?.status === "ok" ? transactionStructureHref(agreementUuid) : null
      }
    />
  );
  const findPanel = (
    <FindPanel
      id="reader-find"
      panelRef={findPanelRef}
      inputRef={findInputRef}
      onClose={closeFind}
      find={find}
      className="reader-find-floating"
    />
  );

  return (
    <div style={{ overflowX: "clip" }}>
      {/* Keep the header opaque so body text never shows through. */}
      <ReaderHeader
        headerRef={headerRef}
        agreementUuid={agreementUuid}
        agreement={agreement}
        origin={origin}
        isMobile={isMobile}
        isDesktopContents={isDesktopContents}
        title={title}
        acquirerName={acquirerName}
        showAcquirer={showAcquirer}
        findOpen={findOpen}
        findPanel={findPanel}
        findButtonRef={findButtonRef}
        onToggleFind={findOpen ? closeFind : openFind}
        keptTerms={keptTerms}
        findTerms={!isMobile && keptTerms.length > 0 && (
          <FindTerms terms={keptTerms} onEdit={editTerm} onRemove={find.removeTerm} findButtonRef={findButtonRef} />
        )}
        contentsOpen={contentsOpen}
        contentsButtonRef={contentsButtonRef}
        optionsButtonRef={optionsButtonRef}
        showContentsPanel={showContentsPanel}
        onToggleContents={toggleContents}
        details={details}
        onOpenDetailsSheet={() => setDetailsSheetOpen(true)}
        showBodyOnly={showBodyOnly}
        onShowBodyOnlyChange={(bodyOnly) => {
          holdPlace();
          setShowBodyOnly(bodyOnly);
        }}
        textSize={textSize}
        onTextSizeChange={(size) => {
          if (size !== textSize) holdPlace();
          setTextSize(size);
          writeTextSize(size);
        }}
        readingOptions={readingOptions}
        onReadingOptionsChange={(options) => {
          setReadingOptions(options);
          writeReadingOptions(options);
        }}
        hasOverlay={overlay !== null}
        termMode={termMode}
        onTermModeChange={setTermMode}
        breadcrumb={breadcrumb ?? (docSections.size ? headingTrail : null)}
        onJumpToOutline={breadcrumb ? jumpToOutline : scrollToSection}
        matchStrip={!isMobile && matchStrip}
        hasPins={pins.items.length > 0}
        savedExcerpts={user && (
          <ReaderSavedExcerpts
            key={JSON.stringify([user.id, agreementUuid])}
            pins={pins}
            requestedId={docReady && historyState?.readerY == null ? requestedExcerpt : undefined}
            userId={user.id}
            agreementUuid={agreementUuid}
            contentRef={contentRef}
            onGoToSection={(uuid, options) => {
              if (!yieldsToPlace(options)) scrollToSection(uuid, options);
            }}
            onGoToExcerpt={(location, section, quote, options) => {
              if (yieldsToPlace(options)) return;
              // A cached excerpt may resolve before the queued section jump.
              restoredPositionRef.current = true;
              goToExcerpt(location, section, quote, options);
            }}
            claimFocus={claimFocus}
          />
        )}
        excerpts={user && (
          <ReaderExcerpts
            key={JSON.stringify([user.id, agreementUuid])}
            pins={pins}
            userId={user.id}
            agreementUuid={agreementUuid}
            target={target}
            acquirer={acquirer}
            contentRef={contentRef}
            onGoToSection={scrollToSection}
            onGoToExcerpt={({ location, sectionUuid, quote }) => goToExcerpt(location, sectionUuid, quote)}
            claimFocus={claimFocus}
          />
        )}
      />

      <section
        aria-labelledby="agreement-reader-title"
        className={cn(
          "app-frame pb-8",
          "print:block print:max-w-none print:px-0 print:py-0",
          showContentsPanel && "reader-columns",
        )}
      >
        {showContentsPanel ? (
          <ReaderContentsPanel stickyBottom={stickyBottom} onHide={() => {
            setContentsOpen(false);
            focusContentsButton();
          }}>
            {contents}
          </ReaderContentsPanel>
        ) : null}

        <div className="mx-auto w-full min-w-0 max-w-[720px] pt-5 sm:pt-6 print:max-w-none print:pt-0">
          <ReaderFacts
            agreement={agreement}
            acquirerName={acquirerName}
            showAcquirer={showAcquirer}
            focusSectionUuid={focusSectionUuid}
          />

          <article
            className="relative"
            aria-labelledby="agreement-reader-title"
            aria-busy={!docReady}
          >
            <div ref={contentRef} className="agreement-reader-content min-w-0">
              {docReady && renderedXml !== null ? (
                <XMLRenderer
                  xmlContent={renderedXml}
                  definitions={definitions}
                  isMobile={isMobile}
                  className={cn(
                    // No leading-*: each text size brings its own line height.
                    "text-foreground wrap-break-word",
                    agreementTextSizeClass,
                  )}
                  showBodyOnly={showBodyOnly}
                  findTerms={find.appliedTerms}
                  findOpen={textFindOpen}
                  readingOptions={readingOptions}
                  searchPattern={searchPattern}
                  matchedSectionUuids={matchedSet}
                  currentMatchUuid={currentMatchUuid}
                  revealRequest={revealRequest}
                  renderSectionActions={renderSectionActions}
                  readerIndex={readerIndex}
                  termMode={termMode}
                  onOverlayChange={setOverlay}
                />
              ) : (
                <div role="status" className="space-y-3">
                  <span className="sr-only">Loading agreement text</span>
                  <Skeleton className="h-5 w-1/2" />
                  <Skeleton className="h-4 w-full" />
                  <Skeleton className="h-4 w-11/12" />
                  <Skeleton className="h-4 w-4/5" />
                </div>
              )}
            </div>
          </article>
          {docReady && <AboutAgreement agreementUuid={agreementUuid} />}
        </div>
      </section>

      {isMobile && docReady && matchStrip && (
        <div
          ref={matchDockRef}
          className="sticky bottom-0 z-30 border-t border-border bg-background px-3 pt-1.5 pb-[calc(0.375rem+env(safe-area-inset-bottom))] print:hidden"
        >
          {matchStrip}
        </div>
      )}

      <Sheet open={tocSheetOpen} onOpenChange={setTocSheetOpen}>
        <SheetContent
          side="left"
          className="flex w-[min(356px,100vw)] flex-col gap-0 overflow-hidden p-0"
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            if (!claimFocus(event)) focusContentsButton();
          }}
          onOpenAutoFocus={(event) => {
            const current = (event.target as HTMLElement).querySelector<HTMLElement>('button[aria-current="true"]');
            if (current) {
              event.preventDefault();
              current.focus({ preventScroll: true });
            }
          }}
        >
          <div className="shrink-0 border-b border-border bg-background py-3 pl-4 pr-12">
            <SheetTitle className="text-base">Contents</SheetTitle>
            <SheetDescription className="sr-only">
              Browse agreement sections and jump to one.
            </SheetDescription>
          </div>
          <div data-toc-scroller="" className="min-h-0 flex-1 overflow-y-auto overscroll-contain py-2">
            {contents}
          </div>
        </SheetContent>
      </Sheet>

      {overlay && docReady ? (
        <ReaderOverlayLayer
          overlay={overlay}
          containerRef={contentRef}
          isMobile={isMobile}
          onFollowXref={followXref}
          onFollowOutline={followOutline}
          onGoToAnchor={followDefinition}
          claimFocus={claimFocus}
        />
      ) : null}

      {overlay && historyState?.readerJump ? (
        <Button
          type="button"
          variant="outline"
          size="sm"
          className={cn(
            "fixed left-1/2 z-30 -translate-x-1/2 gap-1.5 rounded-full bg-background shadow-overlay print:hidden",
            showMatchStrip && isMobile ? "bottom-[calc(5rem+env(safe-area-inset-bottom))]" : "bottom-6",
          )}
          onClick={goBack}
        >
          <ArrowLeft className="h-4 w-4" aria-hidden="true" />
          {historyState.readerBack ? `Back to ${historyState.readerBack}` : "Back"}
        </Button>
      ) : null}

      <Sheet open={detailsSheetOpen} onOpenChange={setDetailsSheetOpen}>
        <SheetContent
          side="bottom"
          className="max-h-[85vh] overflow-y-auto"
          onCloseAutoFocus={(event) => {
            // The menu item that opened this sheet is gone.
            event.preventDefault();
            optionsButtonRef.current?.focus({ preventScroll: true });
          }}
        >
          <SheetTitle className="mb-2 text-base">Deal details</SheetTitle>
          <SheetDescription className="sr-only">Metadata for this agreement.</SheetDescription>
          {details}
        </SheetContent>
      </Sheet>
    </div>
  );
}
