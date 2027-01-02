import type { ReactNode } from "react";

import { Eyebrow } from "@/components/ui/eyebrow";
import { cn } from "@/lib/utils";

export interface PageHeaderProps {
  /** Optional small label above the title. */
  eyebrow?: ReactNode;
  title: ReactNode;
  /** One or two sentences under the title. */
  description?: ReactNode;
  /**
   * Right-aligned controls. They stack under the text on mobile, and where the
   * title column would be narrower than 12rem.
   */
  actions?: ReactNode;
  /** id for the h1 (e.g. for aria-labelledby). */
  titleId?: string;
  className?: string;
}

/**
 * Page title block. The h1 is sized with clamp() so short titles never wrap
 * at desktop width. PageShell renders it for you when given `title`; render it
 * directly only for pages that build their own frame.
 */
export function PageHeader({
  eyebrow,
  title,
  description,
  actions,
  titleId,
  className,
}: PageHeaderProps) {
  return (
    <header
      className={cn(
        "mb-6 flex flex-col gap-3 sm:mb-8 sm:flex-row sm:flex-wrap sm:items-end sm:justify-between sm:gap-x-6",
        className,
      )}
    >
      <div className="min-w-0 sm:flex-1 sm:basis-48">
        {eyebrow ? <Eyebrow className="mb-2">{eyebrow}</Eyebrow> : null}
        <h1
          id={titleId}
          className="text-[clamp(1.75rem,1.25rem+1.6vw,2.5rem)] font-[560] leading-[1.15] tracking-[-0.045em] text-foreground wrap-anywhere"
        >
          {title}
        </h1>
        {description ? (
          <div className="mt-2.5 text-sm leading-relaxed tracking-[-0.01em] text-muted-foreground sm:text-base">
            {description}
          </div>
        ) : null}
      </div>
      {actions ? (
        <div className="flex max-w-full shrink-0 flex-wrap items-center gap-2">
          {actions}
        </div>
      ) : null}
    </header>
  );
}
