import { useEffect, useId, useRef, useState } from "react";

import { TransactionChartHint } from "@/components/transaction-chart/TransactionChartHint";
import { cn } from "@/lib/utils";
import {
  BADGE_R,
  BOX_PAD_X,
  BOX_TEXT,
  CAPTION_DOT_W,
  entityCaption,
  entityTypeLine,
  type LayoutFlow,
  type LayoutNode,
  type LayoutPanel,
  type Point,
} from "@/lib/transaction-chart-layout";
import {
  ACTION_KIND_LABELS,
  CONSIDERATION_KIND_LABELS,
  type ActionKind,
  type ConsiderationKind,
} from "@shared/transaction-chart";

export { entityCaption, entityTypeLine };

function polylinePath(points: Point[]): string {
  return points
    .map((point, i) => `${i === 0 ? "M" : "L"} ${point.x} ${point.y}`)
    .join(" ");
}

function flowPath(flow: LayoutFlow): string {
  const points = flow.points as Point[];
  if (flow.control) {
    const end = points[points.length - 1];
    return `M ${points[0].x} ${points[0].y} Q ${flow.control.x} ${flow.control.y} ${end.x} ${end.y}`;
  }
  return polylinePath(points);
}

export function flowKindLabel(flow: Pick<LayoutFlow, "type" | "kind">): string {
  return flow.type === "action"
    ? ACTION_KIND_LABELS[flow.kind as ActionKind]
    : CONSIDERATION_KIND_LABELS[flow.kind as ConsiderationKind];
}

const SIDE_DOT: Record<LayoutNode["side"], string> = {
  acquirer: "bg-chart-1",
  target: "bg-chart-3",
  neutral: "bg-chart-neutral",
};

/** Clamp a text to the lines the layout made room for. */
function clampStyle(lines: number, lineHeight: number) {
  return {
    display: "-webkit-box",
    WebkitBoxOrient: "vertical" as const,
    WebkitLineClamp: Math.max(1, lines),
    lineHeight: `${lineHeight}px`,
    overflow: "hidden",
  };
}

/** Everything a box says, on one line, for its tooltip and screen readers. */
export function entityDescription(node: LayoutNode): string {
  const typeLine = entityTypeLine(node.entity);
  return [
    `${entityCaption(node)}: ${node.entity.name}`,
    typeLine,
    node.entity.note,
  ]
    .filter(Boolean)
    .join(" · ");
}

function EntityBox({ node }: { node: LayoutNode }) {
  const { entity, textLines } = node;
  const rounded =
    entity.entity_type === "group" || entity.entity_type === "individual";
  const typeLine = entityTypeLine(entity);
  return (
    <div
      data-entity={entity.id}
      title={entityDescription(node)}
      style={{
        left: node.x,
        top: node.y,
        width: node.w,
        height: node.h,
        paddingLeft: rounded ? BOX_PAD_X.rounded : BOX_PAD_X.square,
        paddingRight: rounded ? BOX_PAD_X.rounded : BOX_PAD_X.square,
      }}
      className={cn(
        "absolute flex flex-col items-center justify-center overflow-hidden border bg-card text-center shadow-xs",
        rounded ? "rounded-[42px]" : "rounded-md",
        entity.entity_type === "business" || node.leaving
          ? "border-dashed border-foreground/40"
          : "border-foreground/25",
      )}
    >
      <div className="flex max-w-full items-start justify-center">
        <span
          className={cn(
            "mt-[3.5px] size-1.5 shrink-0 rounded-full",
            SIDE_DOT[node.side],
          )}
          style={{ marginRight: CAPTION_DOT_W - 6 }}
          aria-hidden="true"
        />
        <span
          className="min-w-0 break-words text-[10px] font-semibold uppercase text-muted-foreground"
          style={clampStyle(textLines.caption, BOX_TEXT.caption.line)}
        >
          {entityCaption(node)}
        </span>
      </div>
      <div
        className="mt-0.5 max-w-full break-words text-[13px] font-semibold text-foreground"
        style={clampStyle(textLines.name, BOX_TEXT.name.line)}
      >
        {entity.name}
      </div>
      {typeLine ? (
        <div
          className="mt-0.5 max-w-full break-words text-[11px] text-muted-foreground"
          style={clampStyle(textLines.type, BOX_TEXT.type.line)}
        >
          {typeLine}
        </div>
      ) : null}
    </div>
  );
}

function FlowBadge({
  flow,
  className,
}: {
  flow: Pick<LayoutFlow, "key" | "type">;
  className?: string;
}) {
  return (
    <span
      className={cn(
        "inline-flex shrink-0 items-center justify-center rounded-full text-[11px] font-semibold leading-none",
        flow.type === "action"
          ? "bg-foreground text-background"
          : "bg-success text-success-foreground",
        className,
      )}
      style={{ width: BADGE_R * 2, height: BADGE_R * 2 }}
    >
      {flow.key}
    </span>
  );
}

/** The name a legend line or a hint uses for an entity of the panel. */
function shortNames(panel: LayoutPanel): Map<string, string> {
  return new Map(panel.nodes.map((node) => [node.id, entityCaption(node)]));
}

/** What one lettered arrow is: its kind, its text, and its two ends. */
function FlowText({
  flow,
  names,
}: {
  flow: LayoutFlow;
  names: Map<string, string>;
}) {
  return (
    <>
      <span className="font-medium text-foreground">
        {flowKindLabel(flow)}.
      </span>{" "}
      <span className="text-foreground/80">{flow.label}</span>
      {flow.from !== flow.to ? (
        <span className="block text-xs text-muted-foreground">
          {names.get(flow.from)} → {names.get(flow.to)}
        </span>
      ) : null}
    </>
  );
}

export interface TransactionChartDiagramProps {
  panel: LayoutPanel;
  /** Accessible name of the drawing, e.g. "Step 1: The Offer". */
  label: string;
  className?: string;
  /**
   * Letter of the arrow to draw strongly while the others fade. Pass it with
   * `onActiveFlowChange` to share the highlight with the legend.
   */
  activeFlow?: string | null;
  onActiveFlowChange?: (key: string | null) => void;
}

/**
 * One panel of a structure chart: entity boxes, ownership lines, and (for a
 * step) lettered arrows that the legend below the drawing explains. The
 * drawing keeps its natural size and scrolls sideways on a narrow screen.
 */
export function TransactionChartDiagram({
  panel,
  label,
  className,
  activeFlow,
  onActiveFlowChange,
}: TransactionChartDiagramProps) {
  const reactId = useId();
  // The arrow a reader points at, in the drawing or (through the props) in
  // the legend. `hintFlow` is the arrow whose hint is open; pointing at a
  // legend line highlights an arrow without opening its hint.
  const [ownActive, setOwnActive] = useState<string | null>(null);
  const [hintFlow, setHintFlow] = useState<string | null>(null);
  const active = activeFlow !== undefined ? activeFlow : ownActive;
  const setActive = (key: string | null) => {
    setOwnActive(key);
    onActiveFlowChange?.(key);
  };
  const showHint = (key: string, open: boolean) => {
    if (open) {
      setHintFlow(key);
      setActive(key);
    } else if (hintFlow === key) {
      setHintFlow(null);
      setActive(null);
    }
  };
  const names = shortNames(panel);
  const markerId = reactId.replace(/[^a-zA-Z0-9_-]/g, "");
  const descriptionId = `${markerId}-description`;
  // A drawing wider than its column scrolls sideways. Then it takes keyboard
  // focus, so a reader without a mouse can scroll it with the arrow keys.
  const scrollRef = useRef<HTMLDivElement>(null);
  const [overflows, setOverflows] = useState(false);
  useEffect(() => {
    const element = scrollRef.current;
    if (!element) return;
    // A region that has focus keeps it until the reader moves on, even when
    // the drawing stops overflowing.
    const measure = () =>
      setOverflows(
        (was) =>
          element.scrollWidth > element.clientWidth + 1 ||
          (was && document.activeElement === element),
      );
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [panel]);
  const termOf = new Map(
    panel.nodes.map((node) => [node.id, entityCaption(node)]),
  );
  return (
    <div
      ref={scrollRef}
      className={cn(
        "overflow-x-auto",
        overflows &&
          "rounded-md outline-hidden focus-visible:ring-2 focus-visible:ring-ring",
        className,
      )}
      {...(overflows
        ? {
            tabIndex: 0,
            role: "region",
            "aria-label": "Drawing, scrolls sideways",
            "data-scroll-region": "",
          }
        : {})}
    >
      {/* The drawing is one image to a screen reader; this says what it shows. */}
      <ul id={descriptionId} className="sr-only">
        {panel.nodes.map((node) => (
          <li key={node.id}>{entityDescription(node)}</li>
        ))}
        {panel.ownership.map((edge) => (
          <li key={edge.key}>
            {`${termOf.get(edge.parent)} owns ${termOf.get(edge.child)}${
              edge.label ? `: ${edge.label.fullText}` : ""
            }`}
          </li>
        ))}
      </ul>
      <div
        className="relative mx-auto"
        style={{ width: panel.width, height: panel.height }}
      >
        {/* The drawing itself. The arrow letters sit outside it, below,
            because an image cannot hold buttons. */}
        <div
          role="img"
          aria-label={label}
          aria-describedby={descriptionId}
          className="absolute inset-0"
        >
          <svg
            width={panel.width}
            height={panel.height}
            viewBox={`0 0 ${panel.width} ${panel.height}`}
            className="absolute inset-0"
            aria-hidden="true"
          >
            <defs>
              <marker
                id={`${markerId}-action`}
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 0 L 10 5 L 0 10 z" className="fill-foreground" />
              </marker>
              <marker
                id={`${markerId}-consideration`}
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 0 L 10 5 L 0 10 z" className="fill-success" />
              </marker>
            </defs>
            {panel.ownership.map((edge) => (
              <path
                key={edge.key}
                data-ownership={edge.key}
                d={polylinePath(edge.points)}
                fill="none"
                strokeWidth={1.25}
                strokeLinejoin="round"
                className="stroke-foreground/45"
              />
            ))}
            {panel.flows.map((flow) =>
              flow.points ? (
                <path
                  key={flow.key}
                  data-flow={flow.key}
                  data-active={active === flow.key ? "" : undefined}
                  d={flowPath(flow)}
                  fill="none"
                  strokeWidth={
                    (flow.kind === "merger" ? 2.25 : 1.75) +
                    (active === flow.key ? 0.75 : 0)
                  }
                  strokeDasharray={
                    flow.type === "consideration" ? "5 4" : undefined
                  }
                  strokeLinejoin="round"
                  markerEnd={`url(#${markerId}-${flow.type})`}
                  className={cn(
                    "transition-opacity duration-150",
                    flow.type === "action"
                      ? "stroke-foreground"
                      : "stroke-success",
                    active && active !== flow.key && "opacity-20",
                  )}
                />
              ) : null,
            )}
            {/* A wide unseen line over each arrow, so a mouse can point at it. */}
            {panel.flows.map((flow) =>
              flow.points ? (
                <path
                  key={flow.key}
                  data-flow-hit={flow.key}
                  d={flowPath(flow)}
                  fill="none"
                  stroke="transparent"
                  strokeWidth={14}
                  pointerEvents="stroke"
                  onPointerEnter={(event) => {
                    if (event.pointerType === "mouse") showHint(flow.key, true);
                  }}
                  onPointerLeave={(event) => {
                    if (event.pointerType === "mouse")
                      showHint(flow.key, false);
                  }}
                />
              ) : null,
            )}
          </svg>
          {panel.nodes.map((node) => (
            <EntityBox key={node.id} node={node} />
          ))}
          {panel.ownership.map((edge) =>
            edge.label ? (
              <span
                key={edge.key}
                title={edge.label.fullText}
                style={{
                  left: edge.label.x,
                  top: edge.label.y,
                  width: edge.label.w,
                  height: edge.label.h,
                  lineHeight: `${BOX_TEXT.pill.line}px`,
                }}
                className={cn(
                  "absolute flex flex-col items-center justify-center whitespace-nowrap border border-border bg-background text-center text-[11px] text-muted-foreground",
                  edge.label.lines.length > 1 ? "rounded-lg" : "rounded-full",
                )}
              >
                {edge.label.lines.map((line, index) => (
                  <span key={index}>{line}</span>
                ))}
              </span>
            ) : null,
          )}
        </div>
        {panel.flows.map((flow) => (
          <TransactionChartHint
            key={flow.key}
            label={`Arrow ${flow.key}`}
            open={hintFlow === flow.key}
            onOpenChange={(open) => showHint(flow.key, open)}
            trigger={
              <button
                type="button"
                data-flow-badge={flow.key}
                aria-label={`Arrow ${flow.key}`}
                // The unseen margin makes the letter easier to tap.
                className={cn(
                  "absolute rounded-full transition-opacity duration-150 before:absolute before:-inset-1.5 before:content-[''] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring",
                  active && active !== flow.key && "opacity-30",
                )}
                style={{
                  left: flow.badge.x - BADGE_R,
                  top: flow.badge.y - BADGE_R,
                }}
              >
                <FlowBadge flow={flow} className="ring-2 ring-card" />
              </button>
            }
          >
            <FlowText flow={flow} names={names} />
          </TransactionChartHint>
        ))}
      </div>
    </div>
  );
}

/** What each lettered arrow of a step panel is. */
export function TransactionChartLegend({
  panel,
  activeFlow = null,
  onActiveFlowChange,
}: {
  panel: LayoutPanel;
  /** Letter of the arrow a reader points at in the drawing. */
  activeFlow?: string | null;
  onActiveFlowChange?: (key: string | null) => void;
}) {
  if (panel.flows.length === 0) return null;
  const names = shortNames(panel);
  return (
    <ol className="space-y-1">
      {panel.flows.map((flow) => (
        <li
          key={flow.key}
          data-legend-flow={flow.key}
          data-active={activeFlow === flow.key ? "" : undefined}
          onPointerEnter={(event) => {
            if (event.pointerType === "mouse") onActiveFlowChange?.(flow.key);
          }}
          onPointerLeave={(event) => {
            if (event.pointerType === "mouse") onActiveFlowChange?.(null);
          }}
          className={cn(
            "-mx-2 flex gap-2.5 rounded-md px-2 py-0.5 text-sm transition-colors duration-150",
            activeFlow === flow.key && "bg-muted",
          )}
        >
          <FlowBadge flow={flow} className="mt-px" />
          <div className="min-w-0">
            <FlowText flow={flow} names={names} />
          </div>
        </li>
      ))}
    </ol>
  );
}

/** The three kinds of line a panel draws. */
export function TransactionChartKey({ showFlows }: { showFlows: boolean }) {
  return (
    <ul className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted-foreground">
      <li className="flex items-center gap-1.5">
        <svg width="22" height="8" aria-hidden="true">
          <path
            d="M 0 4 H 22"
            strokeWidth={1.25}
            className="stroke-foreground/45"
          />
        </svg>
        Ownership
      </li>
      {showFlows ? (
        <>
          <li className="flex items-center gap-1.5">
            <svg width="22" height="8" aria-hidden="true">
              <path
                d="M 0 4 H 16"
                strokeWidth={2}
                className="stroke-foreground"
              />
              <path
                d="M 15 0.5 L 22 4 L 15 7.5 z"
                className="fill-foreground"
              />
            </svg>
            Legal step
          </li>
          <li className="flex items-center gap-1.5">
            <svg width="22" height="8" aria-hidden="true">
              <path
                d="M 0 4 H 16"
                strokeWidth={1.75}
                strokeDasharray="4 3"
                className="stroke-success"
              />
              <path d="M 15 0.5 L 22 4 L 15 7.5 z" className="fill-success" />
            </svg>
            Consideration
          </li>
        </>
      ) : null}
    </ul>
  );
}
