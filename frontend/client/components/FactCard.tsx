import type { ReactNode } from "react";
import type { LucideIcon } from "lucide-react";
import { Link } from "react-router-dom";
import { ArrowRight, ArrowUpRight } from "lucide-react";

import { Eyebrow } from "@/components/ui/eyebrow";
import { cn } from "@/lib/utils";

export interface FactCardProps {
  icon?: LucideIcon;
  eyebrow?: ReactNode;
  title: ReactNode;
  description?: ReactNode;
  /** Makes the whole card a link. Internal paths use the router; http(s) opens a new tab. */
  href?: string;
  /** Heading level for the title. Defaults to h3. */
  titleAs?: "h2" | "h3" | "h4";
  className?: string;
  children?: ReactNode;
}

/**
 * An icon, eyebrow, title, one or two sentences, and an
 * optional link. Used for channel lists, feature facts and "next step" cards.
 */
export function FactCard({
  icon: Icon,
  eyebrow,
  title,
  description,
  href,
  titleAs: Title = "h3",
  className,
  children,
}: FactCardProps) {
  const external = href?.startsWith("http");
  const Arrow = external ? ArrowUpRight : ArrowRight;
  // On phones the icon sits beside the text so a stack of cards stays short;
  // from sm up it sits above the text.
  const body = (
    <div className="flex items-start gap-4 sm:block">
      {Icon ? (
        <Icon className="mt-0.5 size-5 shrink-0 text-foreground sm:mb-3" strokeWidth={1.7} aria-hidden="true" />
      ) : null}
      <div className="min-w-0">
        {eyebrow ? <Eyebrow className="mb-1">{eyebrow}</Eyebrow> : null}
        <Title className="flex items-center justify-between gap-2 text-base font-[550] tracking-tight text-foreground group-hover:text-primary">
          {title}
          {href ? (
            <Arrow
              className="size-4 shrink-0"
              aria-hidden="true"
            />
          ) : null}
        </Title>
        {description ? (
          <div className="mt-1.5 text-sm leading-relaxed text-muted-foreground">
            {description}
          </div>
        ) : null}
        {children}
      </div>
    </div>
  );

  const frame = cn(
    "block border-t border-border py-4",
    href &&
      "group transition-colors hover:border-primary focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background",
    className,
  );

  if (!href) return <div className={frame}>{body}</div>;
  if (/^(https?:|mailto:)/.test(href)) {
    return (
      <a
        href={href}
        className={frame}
        {...(external ? { target: "_blank", rel: "noopener noreferrer" } : {})}
      >
        {body}
        {external ? <span className="sr-only"> (opens in a new tab)</span> : null}
      </a>
    );
  }
  return (
    <Link to={href} className={frame}>
      {body}
    </Link>
  );
}
