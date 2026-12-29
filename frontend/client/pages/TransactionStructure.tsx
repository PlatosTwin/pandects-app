import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MutableRefObject,
} from "react";
import { ChevronLeft, ChevronRight, Lock } from "lucide-react";
import {
  Link,
  useLocation,
  useParams,
  useSearchParams,
} from "react-router-dom";

import { PageShell } from "@/components/PageShell";
import { EmptyState, ErrorState } from "@/components/StateMessage";
import {
  TransactionChartDiagram,
  TransactionChartKey,
  TransactionChartLegend,
  entityTypeLine,
} from "@/components/transaction-chart/TransactionChartDiagram";
import { TransactionChartHint } from "@/components/transaction-chart/TransactionChartHint";
import { Badge, badgeVariants } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Eyebrow } from "@/components/ui/eyebrow";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { Skeleton } from "@/components/ui/skeleton";
import { useAgreementSections } from "@/hooks/use-agreement";
import { useTransactionChart } from "@/hooks/use-transaction-chart";
import { buildAgreementHref } from "@/lib/agreement-links";
import { buildLoginPathWithNext } from "@/lib/auth-next";
import { formatDateValue } from "@/lib/format-utils";
import {
  buildChartPanels,
  type LayoutPanel,
} from "@/lib/transaction-chart-layout";
import { isTransactionChartsEnabled } from "@/lib/transaction-charts";
import NotFound from "@/pages/NotFound";
import { cn } from "@/lib/utils";
import {
  ENTITY_ROLE_LABELS,
  STRUCTURE_FEATURE_DEFINITIONS,
  STRUCTURE_FEATURE_LABELS,
  STRUCTURE_TYPE_DEFINITIONS,
  STRUCTURE_TYPE_LABELS,
  type TransactionChart,
} from "@shared/transaction-chart";

/** How the page shows a chart: every step with its text, or one figure at a time. */
type ChartView = "text" | "figures";

const VIEW_OPTIONS = [
  { value: "text", label: "Text" },
  { value: "figures", label: "Figures" },
] as const;

/** The page's reading measure (PageShell "docs"). Drawings may be wider. */
const READING_MEASURE = 720;

function PanelFrame({
  panel,
  label,
  frameWidth,
  activeFlow,
  onActiveFlowChange,
}: {
  panel: LayoutPanel;
  label: string;
  frameWidth: number;
  activeFlow: string | null;
  onActiveFlowChange: (key: string | null) => void;
}) {
  return (
    <div
      // A drawing wider than the reading measure breaks out of it, centered,
      // and every drawing on the page uses the same frame width.
      className="relative left-1/2 -translate-x-1/2 rounded-lg border border-border bg-card shadow-raised"
      style={{ width: `min(${frameWidth}px, calc(100vw - 2rem))` }}
    >
      <TransactionChartDiagram
        panel={panel}
        label={label}
        activeFlow={activeFlow}
        onActiveFlowChange={onActiveFlowChange}
      />
      <div className="border-t border-border/50 px-4 py-2.5">
        <TransactionChartKey showFlows={panel.kind === "step"} />
      </div>
    </div>
  );
}

/** What the page calls one panel. */
function panelText(panel: LayoutPanel, stepCount: number) {
  const step = panel.step;
  if (!step) {
    return {
      eyebrow: "After closing",
      heading: "Post-closing structure",
      label: "Post-closing structure",
      short: "After closing",
    };
  }
  return {
    eyebrow: `Step ${step.order} of ${stepCount}${step.timing ? ` · ${step.timing}` : ""}`,
    heading: step.title,
    label: `Step ${step.order}: ${step.title}`,
    short: String(step.order),
  };
}

/**
 * One drawing with its lettered legend. Pointing at an arrow, its letter or
 * its legend line marks the same arrow in both places.
 */
function PanelFigure({
  panel,
  label,
  frameWidth,
}: {
  panel: LayoutPanel;
  label: string;
  frameWidth: number;
}) {
  const [activeFlow, setActiveFlow] = useState<string | null>(null);
  return (
    <>
      <PanelFrame
        panel={panel}
        label={label}
        frameWidth={frameWidth}
        activeFlow={activeFlow}
        onActiveFlowChange={setActiveFlow}
      />
      <TransactionChartLegend
        panel={panel}
        activeFlow={activeFlow}
        onActiveFlowChange={setActiveFlow}
      />
    </>
  );
}

/** A structure chip. One with a definition explains its term on hover or tap. */
function StructureChip({
  label,
  definition,
  variant,
}: {
  label: string;
  definition: string | null;
  variant: "outline" | "secondary";
}) {
  if (!definition) return <Badge variant={variant}>{label}</Badge>;
  return (
    <TransactionChartHint
      label={label}
      trigger={
        <button
          type="button"
          className={cn(badgeVariants({ variant }), "cursor-help")}
        >
          {label}
        </button>
      }
    >
      {definition}
    </TransactionChartHint>
  );
}

const DECK_ARROW_CLASS =
  "h-8 w-8 aria-disabled:pointer-events-none aria-disabled:opacity-40";

/**
 * The figures view: one drawing at a time. The step control and the previous
 * and next buttons sit above the frame and never move, and the left and right
 * arrow keys do the same as the buttons.
 */
function FigureDeck({
  panels,
  stepCount,
  frameWidth,
  activeKey,
  onSelect,
  takeFocusRef,
  renderSections,
}: {
  panels: LayoutPanel[];
  stepCount: number;
  frameWidth: number;
  activeKey: string | null;
  onSelect: (key: string) => void;
  /** Set when the reader has just switched to this view. */
  takeFocusRef: MutableRefObject<boolean>;
  renderSections: (panel: LayoutPanel) => React.ReactNode;
}) {
  const rootRef = useRef<HTMLElement>(null);
  const found = panels.findIndex((panel) => panel.key === activeKey);
  const index = found === -1 ? 0 : found;
  const panel = panels[index];
  const text = panelText(panel, stepCount);

  // The reader who has just pressed "Figures" can use the arrow keys at once.
  useEffect(() => {
    if (!takeFocusRef.current) return;
    takeFocusRef.current = false;
    rootRef.current?.focus({ preventScroll: true });
  }, [takeFocusRef]);

  // The address changes at once but the page draws a moment later. The ref
  // holds the figure the reader has reached, so quick presses each count.
  const indexRef = useRef(index);
  useEffect(() => {
    indexRef.current = index;
  }, [index]);
  const go = useCallback(
    (next: number) => {
      const target = panels[next];
      if (!target || next === indexRef.current) return;
      indexRef.current = next;
      onSelect(target.key);
    },
    [panels, onSelect],
  );

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      if (event.defaultPrevented) return;
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey)
        return;
      // Only when nothing else has the keyboard: the page itself, or a
      // control of this view. Menus and other controls keep their arrow keys.
      const target = event.target as Node | null;
      const free =
        target === document.body ||
        (target !== null && Boolean(rootRef.current?.contains(target)));
      if (!free) return;
      // A drawing that scrolls sideways keeps the arrow keys while it has focus.
      if (target instanceof Element && target.closest("[data-scroll-region]"))
        return;
      event.preventDefault();
      go(indexRef.current + (event.key === "ArrowRight" ? 1 : -1));
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [go]);

  const atStart = index === 0;
  const atEnd = index === panels.length - 1;

  return (
    <section
      ref={rootRef}
      tabIndex={-1}
      aria-label="Figures"
      className="space-y-4 rounded-md outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-4 focus-visible:ring-offset-background"
    >
      <div className="flex items-center justify-between gap-3">
        <nav aria-label="Figure">
          <ol className="inline-flex items-center gap-0.5 rounded-lg border border-border bg-muted/50 p-0.5">
            {panels.map((item, itemIndex) => {
              const itemText = panelText(item, stepCount);
              const current = itemIndex === index;
              return (
                <li key={item.key} className="flex">
                  <button
                    type="button"
                    aria-current={current ? "step" : undefined}
                    aria-label={itemText.label}
                    title={itemText.label}
                    onClick={() => go(itemIndex)}
                    className={cn(
                      "inline-flex h-7 min-w-7 items-center justify-center whitespace-nowrap rounded-md px-2.5 text-xs font-medium tabular-nums text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring",
                      current && "bg-background text-foreground shadow-raised",
                    )}
                  >
                    {itemText.short}
                  </button>
                </li>
              );
            })}
          </ol>
        </nav>
        <div className="flex shrink-0 items-center gap-1.5">
          <Button
            type="button"
            variant="outline"
            size="icon"
            className={DECK_ARROW_CLASS}
            aria-label="Previous figure"
            aria-keyshortcuts="ArrowLeft"
            aria-disabled={atStart}
            onClick={() => go(indexRef.current - 1)}
          >
            <ChevronLeft aria-hidden="true" />
          </Button>
          <Button
            type="button"
            variant="outline"
            size="icon"
            className={DECK_ARROW_CLASS}
            aria-label="Next figure"
            aria-keyshortcuts="ArrowRight"
            aria-disabled={atEnd}
            onClick={() => go(indexRef.current + 1)}
          >
            <ChevronRight aria-hidden="true" />
          </Button>
        </div>
      </div>
      <div aria-live="polite" aria-atomic="true">
        <Eyebrow className="mb-1">{text.eyebrow}</Eyebrow>
        <h2 id="figure-heading">{text.heading}</h2>
      </div>
      <PanelFigure
        key={panel.key}
        panel={panel}
        label={text.label}
        frameWidth={frameWidth}
      />
      {renderSections(panel)}
    </section>
  );
}

/** What a signed-out reader is missing, and the way to sign in. */
function PreviewNotice({ hiddenSteps }: { hiddenSteps: number }) {
  const location = useLocation();
  const missing =
    hiddenSteps > 0
      ? `the other ${hiddenSteps} ${hiddenSteps === 1 ? "step" : "steps"} and the structure after the closing`
      : "the structure after the closing";
  return (
    <aside
      aria-label="Preview"
      className="flex flex-col gap-3 rounded-lg border border-border bg-muted/40 p-4 sm:flex-row sm:items-center sm:justify-between"
    >
      <p className="flex items-start gap-2 text-sm text-foreground/80">
        <Lock
          className="mt-0.5 h-4 w-4 shrink-0 text-muted-foreground"
          aria-hidden="true"
        />
        <span>
          This is a preview. Sign in to see the full chart, with {missing}.
        </span>
      </p>
      <Button asChild size="sm" className="shrink-0">
        <Link
          to={buildLoginPathWithNext(
            `${location.pathname}${location.search}${location.hash}`,
          )}
        >
          Sign in
        </Link>
      </Button>
    </aside>
  );
}

function ChartBody({
  chart,
  hiddenSteps,
  agreementUuid,
  view,
  figureKey,
  onFigureChange,
  takeFocusRef,
  scrollTargetRef,
}: {
  chart: TransactionChart;
  /**
   * Null for the whole chart. For a signed-out preview, how many steps the
   * server left out; the preview never shows the structure after the closing.
   */
  hiddenSteps: number | null;
  agreementUuid: string;
  view: ChartView;
  /** Key of the figure the figures view shows; null or unknown = the first. */
  figureKey: string | null;
  onFigureChange: (key: string) => void;
  takeFocusRef: MutableRefObject<boolean>;
  /**
   * Set to the figure the reader was on when they switch back to the text
   * view ("" for the first figure), so the text view opens at that step.
   */
  scrollTargetRef: MutableRefObject<string | null>;
}) {
  const location = useLocation();
  const isPreview = hiddenSteps !== null;
  const panels = useMemo(() => {
    const all = buildChartPanels(chart);
    return isPreview ? all.filter((panel) => panel.kind !== "post") : all;
  }, [chart, isPreview]);
  const { sections } = useAgreementSections(agreementUuid);
  const sectionTitle = useMemo(() => {
    const titles = new Map<string, string>();
    for (const section of sections) {
      const title = section.section_title || section.article_title;
      if (section.section_uuid && title)
        titles.set(section.section_uuid, title);
    }
    return titles;
  }, [sections]);
  const frameWidth = Math.max(
    READING_MEASURE,
    ...panels.map((panel) => panel.width),
  );
  const stepCount = chart.steps.length + (hiddenSteps ?? 0);
  const previewNotice = isPreview ? (
    <PreviewNotice hiddenSteps={hiddenSteps} />
  ) : null;

  useEffect(() => {
    if (view !== "text") return;
    const key = scrollTargetRef.current;
    if (key === null) return;
    scrollTargetRef.current = null;
    const target = panels.find((panel) => panel.key === key);
    // The first figure (no step in the URL) returns to the top of the page.
    if (!target || target.key === panels[0]?.key) {
      window.scrollTo?.({ top: 0 });
      return;
    }
    document
      .getElementById(`panel-${target.key}`)
      ?.closest("section")
      ?.scrollIntoView?.({ block: "start" });
  }, [view, panels, scrollTargetRef]);

  const chips = (
    <div className="flex min-h-7 flex-wrap items-center gap-2">
      <StructureChip
        variant="outline"
        label={STRUCTURE_TYPE_LABELS[chart.structure_type]}
        definition={STRUCTURE_TYPE_DEFINITIONS[chart.structure_type]}
      />
      {chart.features.map((feature) => (
        <StructureChip
          key={feature}
          variant="secondary"
          label={STRUCTURE_FEATURE_LABELS[feature]}
          definition={STRUCTURE_FEATURE_DEFINITIONS[feature]}
        />
      ))}
    </div>
  );
  const sectionLinks = (panel: LayoutPanel) => {
    const step = panel.step;
    if (!step || step.sections.length === 0) return null;
    return (
      <p className="text-xs text-muted-foreground">
        Provided for in:{" "}
        {step.sections.map((sectionUuid, index) => (
          <span key={sectionUuid}>
            {index > 0 ? "; " : ""}
            <Link
              className="text-primary underline-offset-2 hover:underline"
              to={buildAgreementHref({
                agreementUuid,
                sectionUuid,
                from: location,
              })}
            >
              {sectionTitle.get(sectionUuid) ?? `Section ${index + 1}`}
            </Link>
          </span>
        ))}
      </p>
    );
  };
  const disclaimer = (
    <p className="border-t border-border/50 pt-4 text-xs text-muted-foreground">
      This chart was prepared from the agreement text by an AI model and checked
      by software for internal consistency. It is not legal advice. Read the
      cited sections before you rely on it.
    </p>
  );

  if (view === "figures") {
    return (
      <div className="space-y-8">
        <section aria-label="Summary">{chips}</section>
        <FigureDeck
          panels={panels}
          stepCount={stepCount}
          frameWidth={frameWidth}
          activeKey={figureKey}
          onSelect={onFigureChange}
          takeFocusRef={takeFocusRef}
          renderSections={sectionLinks}
        />
        {previewNotice}
        {disclaimer}
      </div>
    );
  }

  return (
    <div className="space-y-12">
      <section aria-label="Summary">
        {chips}
        {chart.summary ? (
          <p className="mt-3 text-base text-foreground">{chart.summary}</p>
        ) : null}
      </section>

      {panels.map((panel) => {
        const step = panel.step;
        const { eyebrow, heading, label } = panelText(panel, stepCount);
        return (
          <section
            key={panel.key}
            aria-labelledby={`panel-${panel.key}`}
            className="scroll-mt-24 space-y-4"
          >
            <div>
              <Eyebrow className="mb-1">{eyebrow}</Eyebrow>
              <h2 id={`panel-${panel.key}`}>{heading}</h2>
              {step ? (
                <p className="mt-2 text-sm text-foreground/80">
                  {step.description}
                </p>
              ) : null}
            </div>
            <PanelFigure panel={panel} label={label} frameWidth={frameWidth} />
            {sectionLinks(panel)}
          </section>
        );
      })}

      {previewNotice}

      <section aria-labelledby="chart-parties" className="space-y-3">
        <h2 id="chart-parties">Parties</h2>
        <dl className="divide-y divide-border/50 border-y border-border/50">
          {chart.entities.map((entity) => (
            <div
              key={entity.id}
              className="grid gap-x-4 gap-y-0.5 py-2 text-sm sm:grid-cols-[160px_minmax(0,1fr)]"
            >
              <dt className="text-xs font-medium uppercase tracking-wide text-muted-foreground sm:pt-0.5">
                {entity.term ?? ENTITY_ROLE_LABELS[entity.role]}
              </dt>
              <dd className="min-w-0">
                <span className="font-medium text-foreground">
                  {entity.name}
                </span>
                {entityTypeLine(entity) ? (
                  <span className="text-muted-foreground">
                    {" "}
                    · {entityTypeLine(entity)}
                  </span>
                ) : null}
                {entity.note ? (
                  <span className="block text-xs text-muted-foreground">
                    {entity.note}
                  </span>
                ) : null}
              </dd>
            </div>
          ))}
        </dl>
      </section>

      {chart.notes.length > 0 ? (
        <section aria-labelledby="chart-notes" className="space-y-2">
          <h2 id="chart-notes">Notes</h2>
          <ul className="list-disc space-y-1.5 pl-5 text-sm text-foreground/80">
            {chart.notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        </section>
      ) : null}

      {chart.uncertainty.length > 0 ? (
        <section aria-labelledby="chart-open-points" className="space-y-2">
          <h2 id="chart-open-points">Not shown or not confirmed</h2>
          <ul className="list-disc space-y-1.5 pl-5 text-sm text-foreground/80">
            {chart.uncertainty.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </section>
      ) : null}

      {disclaimer}
    </div>
  );
}

/** `/agreements/:agreementUuid/transaction-structure` */
export default function TransactionStructurePage() {
  const { agreementUuid } = useParams<{ agreementUuid: string }>();
  const location = useLocation();
  const [searchParams, setSearchParams] = useSearchParams();
  // The view and the figure live in the address, so a link opens the same
  // figure: `?view=figures&step=<step id>`, or `step=post` for the last one.
  const view: ChartView =
    searchParams.get("view") === "figures" ? "figures" : "text";
  const figureKey = searchParams.get("step");
  const takeFocusRef = useRef(false);
  const scrollTargetRef = useRef<string | null>(null);
  const updateSearch = (change: (params: URLSearchParams) => void) => {
    const next = new URLSearchParams(searchParams);
    change(next);
    // Replace, so the Back button leaves the page in one press, and keep the
    // state that says where the reader came from.
    setSearchParams(next, { replace: true, state: location.state });
  };
  const setView = (next: ChartView) => {
    takeFocusRef.current = next === "figures";
    // Back in the text view, open at the figure the reader was on.
    scrollTargetRef.current = next === "text" ? (figureKey ?? "") : null;
    updateSearch((params) => {
      if (next === "figures") {
        params.set("view", "figures");
      } else {
        params.delete("view");
        params.delete("step");
      }
    });
  };
  const setFigure = (key: string) =>
    updateSearch((params) => {
      params.set("view", "figures");
      params.set("step", key);
    });
  const enabled = isTransactionChartsEnabled();
  const query = useTransactionChart(agreementUuid, enabled);
  const data = query.data ?? null;
  const agreementHref = agreementUuid
    ? buildAgreementHref({ agreementUuid })
    : "/search";
  const openAgreement = (
    <Button asChild variant="outline" size="sm">
      <Link to={agreementHref}>Open agreement</Link>
    </Button>
  );

  const agreement = data?.agreement;
  const title = agreement?.target ?? "Transaction structure";
  const description = agreement
    ? [
        agreement.acquirer ? `Acquirer: ${agreement.acquirer}` : null,
        agreement.filing_date
          ? `Filed ${formatDateValue(agreement.filing_date)}`
          : null,
      ]
        .filter(Boolean)
        .join(" · ")
    : undefined;

  let body;
  if (enabled && query.isPending) {
    body = (
      <div className="space-y-4" aria-busy="true">
        <Skeleton className="h-5 w-48" />
        <Skeleton className="h-16 w-full" />
        <Skeleton className="h-72 w-full" />
      </div>
    );
  } else if (query.error) {
    body = (
      <ErrorState error={query.error} onRetry={() => void query.refetch()} />
    );
  } else if (data?.status === "ok" && data.chart && agreementUuid) {
    body = (
      <ChartBody
        chart={data.chart}
        hiddenSteps={data.is_redacted ? data.hidden_steps : null}
        agreementUuid={agreementUuid}
        view={view}
        figureKey={figureKey}
        onFigureChange={setFigure}
        takeFocusRef={takeFocusRef}
        scrollTargetRef={scrollTargetRef}
      />
    );
  } else {
    body = (
      <EmptyState
        title="No structure chart for this agreement"
        body="A chart has not been prepared for this agreement yet."
        action={openAgreement}
      />
    );
  }

  // With the feature off, the page does not exist.
  if (!enabled) return <NotFound />;

  return (
    <PageShell
      layout="docs"
      eyebrow="Transaction structure"
      title={
        <span className="block truncate" title={title}>
          {title}
        </span>
      }
      description={description || undefined}
      actions={
        data?.status === "ok" ? (
          // The view switch sits under the button (beside it on a phone), in the
          // same place in both views, and leaves the chip row its full width.
          <div className="flex flex-row items-center gap-2 sm:flex-col sm:items-end">
            {openAgreement}
            <SegmentedControl
              aria-label="View"
              size="sm"
              value={view}
              onValueChange={setView}
              options={VIEW_OPTIONS}
            />
          </div>
        ) : undefined
      }
    >
      {body}
    </PageShell>
  );
}
