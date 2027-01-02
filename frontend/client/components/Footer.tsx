import { memo, useEffect, useRef, useState } from "react";
import { ArrowRight, ChevronUp } from "lucide-react";
import {
  FOOTER_COLUMNS,
  FOOTER_LINKS,
  SOURCES_METHODS,
  linkKey,
} from "@/components/navigation-links";
import { NavItemLink } from "@/components/NavLinkParts";
import { NavBetaBadge } from "@/components/navigation/NavBetaBadge";
import { cn } from "@/lib/utils";

const footerLink =
  "inline-flex min-h-11 items-center gap-1 rounded-sm font-[450] transition-colors hover:text-primary hover:underline underline-offset-4 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background sm:min-h-8";

function MoreLinks() {
  const menu = useRef<HTMLDetailsElement>(null);
  const [expanded, setExpanded] = useState(false);

  useEffect(() => {
    const details = menu.current;
    if (!expanded || !details) return;

    const dismiss = (event: Event) => {
      const target = event.target;
      // The beta notice uses a portal and returns focus to its button here.
      if (
        target instanceof Element &&
        !details.contains(target) &&
        !target.closest('[role="alertdialog"]')
      ) {
        details.open = false;
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        details.open = false;
        details.querySelector("summary")?.focus();
      }
    };
    document.addEventListener("pointerdown", dismiss);
    document.addEventListener("focusin", dismiss);
    details.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", dismiss);
      document.removeEventListener("focusin", dismiss);
      details.removeEventListener("keydown", onKeyDown);
    };
  }, [expanded]);

  return (
    <details
      ref={menu}
      className="group relative"
      onToggle={(event) => setExpanded(event.currentTarget.open)}
    >
      <summary
        className={cn(footerLink, "cursor-pointer list-none [&::-webkit-details-marker]:hidden")}
      >
        More
        <ChevronUp className="size-3.5 group-open:rotate-180" aria-hidden="true" />
      </summary>
      <div className="absolute right-0 bottom-full z-40 max-h-[min(70svh,100svh-8rem)] w-[min(87vw,44rem)] overflow-y-auto rounded-lg border border-border bg-popover p-4 text-sm text-popover-foreground shadow-overlay sm:p-5">
        <div className="grid grid-cols-2 gap-4 min-[821px]:grid-cols-4">
          {FOOTER_COLUMNS.map((column) => (
            <div key={column.heading}>
              <h2 className="mb-1 text-xs font-semibold text-muted-foreground">
                {column.heading}
              </h2>
              <ul role="list">
                {column.links.map((link) => (
                  <li key={linkKey(link)}>
                    <NavItemLink
                      link={link}
                      className={footerLink}
                      onClick={() => {
                        if (menu.current) menu.current.open = false;
                      }}
                    />
                    {link.dividerAfter && <hr className="my-1.5 border-border" />}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
        <div className="mt-3 flex items-center justify-between gap-3 border-t border-border pt-3 text-xs text-muted-foreground">
          <span suppressHydrationWarning>
            © {new Date().getFullYear()} Nikita Bogdanov
          </span>
          <NavBetaBadge />
        </div>
      </div>
    </details>
  );
}

function FooterComponent() {
  return (
    <footer className="mt-auto bg-background print:hidden">
      <nav
        aria-label="Footer"
        className="app-frame flex min-h-[59px] items-center justify-between gap-3 text-xs text-muted-foreground sm:text-[13px]"
      >
        <NavItemLink link={SOURCES_METHODS} className={footerLink}>
          {SOURCES_METHODS.label}
          <ArrowRight className="size-3.5" aria-hidden="true" />
        </NavItemLink>
        <div className="flex items-center gap-3 sm:gap-5">
          {FOOTER_LINKS.map((link) => (
            <NavItemLink
              key={linkKey(link)}
              link={link}
              className={cn(
                footerLink,
                link.kind === "internal" ? "max-[410px]:hidden" : "max-[550px]:hidden",
              )}
            />
          ))}
          <MoreLinks />
        </div>
      </nav>
    </footer>
  );
}

export default memo(FooterComponent);
