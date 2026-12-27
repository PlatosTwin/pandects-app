import { useState, type ReactNode } from "react";
import { Maximize2 } from "lucide-react";

import { MobileChartModal } from "@/components/MobileChartModal";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export interface ChartPanelProps {
  title: string;
  description?: ReactNode;
  /** Right-aligned controls (SegmentedControl, Select...). Wrap under the title on mobile. */
  controls?: ReactNode;
  /** The chart. Rendered again inside the full-screen modal when expanded. */
  children: ReactNode;
  /** Small print under the chart (sources, definitions). */
  footnote?: ReactNode;
  /**
   * Show an "Expand" button below `sm` that opens the chart full screen.
   * Pass a function to render a different (e.g. taller) chart in the modal.
   */
  mobileExpand?: boolean | (() => ReactNode);
  /** Heading level for the title. Defaults to h2. */
  titleAs?: "h2" | "h3";
  /** id for the title (e.g. for deep links). */
  id?: string;
  className?: string;
}

/** One chart and its controls, description and footnote. */
export function ChartPanel({
  title,
  description,
  controls,
  children,
  footnote,
  mobileExpand = false,
  titleAs: Title = "h2",
  id,
  className,
}: ChartPanelProps) {
  const [expanded, setExpanded] = useState(false);

  return (
    <section
      aria-labelledby={id}
      className={cn("min-w-0 border-t pt-5 sm:pt-6", className)}
    >
      <div className="flex flex-col gap-3 md:flex-row md:items-start md:justify-between md:gap-6">
        <div className="min-w-0">
          <Title id={id} className="text-xl font-[580] leading-tight tracking-[-0.035em]">
            {title}
          </Title>
          {description ? (
            <div className="mt-1.5 text-sm leading-relaxed text-muted-foreground">{description}</div>
          ) : null}
        </div>
        {controls ? (
          <div className="flex max-w-full flex-wrap items-center gap-2 md:shrink-0 md:justify-end">{controls}</div>
        ) : null}
      </div>
      <div className="mt-5 min-w-0">{children}</div>
      {mobileExpand ? (
        <div className="mt-3 sm:hidden">
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => setExpanded(true)}
            aria-label={`Expand ${title} chart`}
          >
            <Maximize2 aria-hidden="true" />
            Expand
          </Button>
          <MobileChartModal
            open={expanded}
            onOpenChange={setExpanded}
            title={title}
            description={typeof description === "string" ? description : undefined}
          >
            <h2 className="mb-4 text-lg font-[580] tracking-[-0.035em]">{title}</h2>
            {typeof mobileExpand === "function" ? mobileExpand() : children}
          </MobileChartModal>
        </div>
      ) : null}
      {footnote ? (
        <div className="mt-4 text-xs text-muted-foreground">{footnote}</div>
      ) : null}
    </section>
  );
}
