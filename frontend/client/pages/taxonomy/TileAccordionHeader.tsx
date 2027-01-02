import type { ReactNode } from "react";
import * as AccordionPrimitive from "@radix-ui/react-accordion";
import { ChevronDown } from "lucide-react";

import { cn } from "@/lib/utils";

/**
 * Accordion header whose trigger is a full-row overlay button instead of a
 * wrapper around the row content. This keeps interactive children (the
 * copy-ID buttons) out of the trigger's DOM subtree — a <button> may not
 * contain another <button>. Row content sits above the overlay with
 * pointer-events disabled, except for controls that opt back in via
 * `pointer-events-auto`.
 */
export function TileAccordionHeader({
  ariaLabel,
  children,
  className,
  headingLevel: HeadingTag,
  titleId,
}: {
  ariaLabel: string;
  children: ReactNode;
  className?: string;
  headingLevel: "h3" | "h4";
  /** The element in the row that names the heading, which would else read the whole row. */
  titleId: string;
}) {
  return (
    <AccordionPrimitive.Header asChild>
      <HeadingTag className="relative flex" aria-labelledby={titleId}>
        <AccordionPrimitive.Trigger
          aria-label={ariaLabel}
          className="absolute inset-0 hover:bg-muted/60 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring [&[data-state=open]+div_.taxonomy-accordion-chevron]:rotate-180"
        />
        <div
          className={cn(
            "pointer-events-none relative flex w-full items-center justify-between gap-4 text-left",
            className,
          )}
        >
          <div className="min-w-0 flex-1">{children}</div>
          <ChevronDown
            className="taxonomy-accordion-chevron h-4 w-4 shrink-0 motion-safe:transition-transform motion-safe:duration-150"
            aria-hidden="true"
          />
        </div>
      </HeadingTag>
    </AccordionPrimitive.Header>
  );
}
