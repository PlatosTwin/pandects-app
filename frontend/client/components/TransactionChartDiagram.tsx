import { useId } from "react";

import { cn } from "@/lib/utils";
import {
  BADGE_R,
  type LayoutFlow,
  type LayoutNode,
  type LayoutPanel,
  type Point,
} from "@/lib/transaction-chart-layout";
import {
  ACTION_KIND_LABELS,
  CONSIDERATION_KIND_LABELS,
  ENTITY_ROLE_LABELS,
  ENTITY_TYPE_LABELS,
  type ActionKind,
  type ConsiderationKind,
} from "@shared/transaction-chart";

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

/** "Delaware corporation", "Cayman Islands company", or null. */
export function entityTypeLine(entity: LayoutNode["entity"]): string | null {
  const type =
    entity.entity_type === "business"
      ? null
      : ENTITY_TYPE_LABELS[entity.entity_type];
  if (entity.jurisdiction && type) return `${entity.jurisdiction} ${type}`;
  if (entity.jurisdiction) return entity.jurisdiction;
  if (!type) return null;
  return type.charAt(0).toUpperCase() + type.slice(1);
}

export function entityCaption(
  node: Pick<LayoutNode, "entity" | "survivorTerm">,
): string {
  const base = node.entity.term ?? ENTITY_ROLE_LABELS[node.entity.role];
  return node.survivorTerm && node.survivorTerm !== base
    ? node.survivorTerm
    : base;
}

const SIDE_DOT: Record<LayoutNode["side"], string> = {
  acquirer: "bg-chart-1",
  target: "bg-chart-3",
  neutral: "bg-chart-neutral",
};

function EntityBox({ node }: { node: LayoutNode }) {
  const { entity } = node;
  const rounded =
    entity.entity_type === "group" || entity.entity_type === "individual";
  const typeLine = entityTypeLine(entity);
  return (
    <div
      data-entity={entity.id}
      title={[entity.name, typeLine, entity.note].filter(Boolean).join(" · ")}
      style={{ left: node.x, top: node.y, width: node.w, height: node.h }}
      className={cn(
        "absolute flex flex-col items-center justify-center border bg-card text-center shadow-xs",
        rounded ? "rounded-[42px] px-4" : "rounded-md px-3",
        entity.entity_type === "business" || node.leaving
          ? "border-dashed border-foreground/40"
          : "border-foreground/25",
      )}
    >
      <div className="flex max-w-full items-center gap-1.5">
        <span
          className={cn("size-1.5 shrink-0 rounded-full", SIDE_DOT[node.side])}
          aria-hidden="true"
        />
        <span className="truncate text-[10px] font-semibold uppercase text-muted-foreground">
          {entityCaption(node)}
        </span>
      </div>
      <div className="mt-0.5 line-clamp-2 max-w-full text-[13px] font-semibold leading-[1.2] text-foreground">
        {entity.name}
      </div>
      {typeLine ? (
        <div className="mt-0.5 max-w-full truncate text-[11px] leading-tight text-muted-foreground">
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

export interface TransactionChartDiagramProps {
  panel: LayoutPanel;
  /** Accessible name of the drawing, e.g. "Step 1: The Offer". */
  label: string;
  className?: string;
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
}: TransactionChartDiagramProps) {
  const markerId = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  return (
    <div className={cn("overflow-x-auto", className)}>
      <div
        role="img"
        aria-label={label}
        className="relative mx-auto"
        style={{ width: panel.width, height: panel.height }}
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
                d={flowPath(flow)}
                fill="none"
                strokeWidth={flow.kind === "merger" ? 2.25 : 1.75}
                strokeDasharray={
                  flow.type === "consideration" ? "5 4" : undefined
                }
                strokeLinejoin="round"
                markerEnd={`url(#${markerId}-${flow.type})`}
                className={
                  flow.type === "action"
                    ? "stroke-foreground"
                    : "stroke-success"
                }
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
              }}
              className="absolute flex items-center justify-center whitespace-nowrap rounded-full border border-border bg-background text-[11px] leading-none text-muted-foreground"
            >
              {edge.label.text}
            </span>
          ) : null,
        )}
        {panel.flows.map((flow) => (
          <span
            key={flow.key}
            title={`${flowKindLabel(flow)}: ${flow.label}`}
            className="absolute"
            style={{
              left: flow.badge.x - BADGE_R,
              top: flow.badge.y - BADGE_R,
            }}
          >
            <FlowBadge flow={flow} className="ring-2 ring-card" />
          </span>
        ))}
      </div>
    </div>
  );
}

/** What each lettered arrow of a step panel is. */
export function TransactionChartLegend({ panel }: { panel: LayoutPanel }) {
  if (panel.flows.length === 0) return null;
  const nameOf = new Map(
    panel.nodes.map((node) => [node.id, node.entity.term ?? node.entity.name]),
  );
  return (
    <ol className="space-y-2">
      {panel.flows.map((flow) => (
        <li key={flow.key} className="flex gap-2.5 text-sm">
          <FlowBadge flow={flow} className="mt-px" />
          <div className="min-w-0">
            <span className="font-medium text-foreground">
              {flowKindLabel(flow)}.
            </span>{" "}
            <span className="text-foreground/80">{flow.label}</span>
            {flow.from !== flow.to ? (
              <span className="block text-xs text-muted-foreground">
                {nameOf.get(flow.from)} → {nameOf.get(flow.to)}
              </span>
            ) : null}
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
