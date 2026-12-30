import { ReferenceLine, useChartWidth } from "recharts";

import {
  CHART_MARKER_FILL,
  CHART_MARKER_STROKE,
  CHART_MARKER_TEXT_FILL,
  CHART_REFERENCE_LINE_STROKE,
  SOURCE_SPLIT_LABEL,
  SOURCE_SPLIT_LAST_DMA_YEAR,
} from "@/lib/chart-palette";

/** A chart's accessible name, with the source change when the chart shows it. */
export function sourceSplitChartLabel(description: string, showSourceSplit: boolean) {
  if (!showSourceSplit) return description;
  return `${description} The dashed line separates the DMA Corpus through ${SOURCE_SPLIT_LAST_DMA_YEAR} from EDGAR filings starting in ${SOURCE_SPLIT_LAST_DMA_YEAR + 1}.`;
}

export function sourceSplitChartMargin(showSourceSplit: boolean) {
  // Reserve the label's own line so it never obscures a bar in 100% mode.
  return { top: showSourceSplit ? 36 : 6, right: 24, left: 8, bottom: 0 };
}

function SplitMarkerLabel({ viewBox }: { viewBox?: { x: number; y: number } }) {
  const width = useChartWidth();
  if (!viewBox || !width) return null;

  const compact = width < 320;
  const label = width < 218
    ? SOURCE_SPLIT_LABEL.replace(/^DMA Corpus through \d+/, "DMA")
    : compact ? SOURCE_SPLIT_LABEL.replace(/ through \d+/, "") : SOURCE_SPLIT_LABEL;
  const rectHeight = 24;
  const rectWidth = Math.max(1, Math.min(width - 2, compact ? 216 : 300));
  const rectX = Math.max(1, Math.min(viewBox.x - rectWidth / 2, width - rectWidth - 1));
  const rectY = viewBox.y - rectHeight - 8;
  const textX = rectX + rectWidth / 2;
  const textY = rectY + rectHeight / 2 + 0.5;

  return (
    <g pointerEvents="none" aria-hidden="true">
      <rect
        x={rectX}
        y={rectY}
        width={rectWidth}
        height={rectHeight}
        rx={4}
        fill={CHART_MARKER_FILL}
        stroke={CHART_MARKER_STROKE}
      />
      <text
        x={textX}
        y={textY}
        fill={CHART_MARKER_TEXT_FILL}
        fontSize={width < 218 ? 11 : 12}
        textAnchor="middle"
        dominantBaseline="middle"
      >
        {label}
      </text>
    </g>
  );
}

/** Marks where a chart's years pass from the DMA Corpus to EDGAR. */
export function SourceSplitLine() {
  return (
    <ReferenceLine
      x={SOURCE_SPLIT_LAST_DMA_YEAR + 0.5}
      stroke={CHART_REFERENCE_LINE_STROKE}
      strokeWidth={1.5}
      strokeDasharray="4 4"
      label={<SplitMarkerLabel />}
    />
  );
}
