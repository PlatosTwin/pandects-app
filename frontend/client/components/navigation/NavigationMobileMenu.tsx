import { Link, useLocation } from "react-router-dom";
import { Menu } from "lucide-react";
import { Fragment, memo, useState, type ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { trackEvent } from "@/lib/analytics";
import {
  DOCS_LINK,
  LEGAL_LINKS,
  NAV_GROUPS,
  PROJECT_LINKS,
  SEARCH_LINK,
  linkKey,
  type InternalNavLink,
  type NavLinkItem,
} from "@/components/navigation-links";
import {
  AvatarInitial,
  NavItemLink,
  useNavAuth,
} from "@/components/NavLinkParts";
import { NavBetaBadge } from "@/components/navigation/NavBetaBadge";
import { NavLogo } from "@/components/navigation/NavLogo";
import { ThemeToggleInline } from "@/components/navigation/ThemeToggle";
import {
  Sheet,
  SheetClose,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
  SheetTrigger,
} from "@/components/ui/sheet";

// Every sheet item carries the same 2px left border so labels line up; the
// active item colors it.
const itemBase =
  "flex min-h-11 items-center gap-2 rounded-md border-l-2 px-3 py-2 text-sm font-medium transition-colors focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background";
const itemActive = "border-primary bg-primary/10 text-primary";
const itemIdle =
  "border-transparent text-foreground hover:bg-accent/60 hover:text-primary";

function SheetSection({ heading, children }: { heading: string; children: ReactNode }) {
  return (
    <div className="mt-4 first:mt-0">
      <div className="pb-1 pl-[calc(0.75rem+2px)] pr-3 text-xs font-semibold text-muted-foreground">
        {heading}
      </div>
      <div className="grid gap-0.5">{children}</div>
    </div>
  );
}

function NavigationMobileMenuComponent() {
  const location = useLocation();
  const [isOpen, setIsOpen] = useState(false);
  const { status, user, logout } = useNavAuth();
  const isActive = (link: NavLinkItem) =>
    link.kind === "internal" && location.pathname === link.to;

  const renderItem = (link: NavLinkItem, event = "nav_primary_click") => (
    <SheetClose asChild key={linkKey(link)}>
      <NavItemLink
        link={link}
        active={isActive(link)}
        onClick={() =>
          trackEvent(event, {
            nav_item: link.label,
            from_path: location.pathname,
            to_path: linkKey(link),
          })
        }
        className={cn(itemBase, isActive(link) ? itemActive : itemIdle)}
      />
    </SheetClose>
  );

  const accountLinks: InternalNavLink[] = [
    { kind: "internal", to: "/account", label: "Account" },
    { kind: "internal", to: "/favorites", label: "Favorites" },
    { kind: "internal", to: "/account/excerpts", label: "Saved excerpts" },
    { kind: "internal", to: "/account/settings", label: "Settings" },
  ];

  return (
    <div className="flex items-center min-[821px]:hidden">
      <Sheet open={isOpen} onOpenChange={setIsOpen}>
        <SheetTrigger asChild>
          <Button variant="ghost" size="icon" className="size-11 [&_svg]:size-5" aria-label="Open menu">
            <Menu className="h-5 w-5" aria-hidden="true" />
          </Button>
        </SheetTrigger>
        <SheetContent side="right" className="w-[min(320px,100vw)] max-w-full p-0">
          <div className="flex h-full flex-col overflow-y-auto overscroll-contain scroll-pt-20">
            <SheetHeader className="sticky top-0 shrink-0 border-b bg-background p-4 text-left">
              <div className="flex items-center gap-3">
                <SheetTitle className="flex items-center gap-3">
                  <NavLogo />
                  <span className="text-[21px] leading-none font-[650] tracking-[-0.055em]">Pandects</span>
                </SheetTitle>
                <NavBetaBadge />
              </div>
              <SheetDescription className="sr-only">
                Primary navigation links and account access.
              </SheetDescription>
            </SheetHeader>

            <nav aria-label="Mobile" className="grow px-2 py-3">
              {NAV_GROUPS.map((group) => (
                <SheetSection key={group.id} heading={group.label}>
                  {group.links.map((link) => (
                    <Fragment key={linkKey(link)}>
                      {renderItem(link, "nav_data_click")}
                      {link.dividerAfter && <hr className="mx-3 my-1 border-border" />}
                    </Fragment>
                  ))}
                </SheetSection>
              ))}

              <div className="mt-4 grid gap-0.5">
                {renderItem(DOCS_LINK)}
                {renderItem(SEARCH_LINK)}
              </div>

              <SheetSection heading="Account">
                {user ? (
                  <>
                    <div className="flex items-center gap-3 py-2 pl-[calc(0.75rem+2px)] pr-3">
                      <AvatarInitial email={user.email} />
                      <span className="min-w-0 truncate text-sm text-foreground">
                        {user.email}
                      </span>
                    </div>
                    {accountLinks.map((link) => renderItem(link, "nav_secondary_click"))}
                    <SheetClose asChild>
                      <button
                        type="button"
                        onClick={() => {
                          logout?.();
                          trackEvent("auth_logout", { from_path: location.pathname });
                        }}
                        className={cn(itemBase, itemIdle, "w-full text-left")}
                      >
                        Sign out
                      </button>
                    </SheetClose>
                  </>
                ) : status === "loading" ? (
                  <div className="ml-[calc(0.75rem+2px)] mr-3 h-9 animate-pulse rounded-md bg-muted/70" aria-hidden="true" />
                ) : (
                  <SheetClose asChild>
                    <Link
                      to="/account"
                      onClick={() => {
                        trackEvent("nav_signin_click", {
                          from_path: location.pathname,
                          to_path: "/account",
                        });
                        trackEvent("auth_open", { from_path: location.pathname, kind: "link" });
                      }}
                      className={cn(itemBase, itemIdle)}
                    >
                      Sign in
                    </Link>
                  </SheetClose>
                )}
              </SheetSection>

              <SheetSection heading="Project">
                {PROJECT_LINKS.map((link) => renderItem(link, "nav_secondary_click"))}
              </SheetSection>
            </nav>

            <div className="border-t border-border p-4 pb-[max(1rem,env(safe-area-inset-bottom))]">
              <div className="flex items-center justify-between gap-3">
                <span className="text-xs font-medium text-muted-foreground">Theme</span>
                <ThemeToggleInline />
              </div>
              <ul
                role="list"
                aria-label="Legal"
                className="mt-3 flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground"
              >
                {LEGAL_LINKS.map((link) => (
                  <li key={link.to}>
                    <SheetClose asChild>
                      <Link
                        to={link.to}
                        className="inline-flex min-h-8 items-center rounded-sm hover:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
                      >
                        {link.label}
                      </Link>
                    </SheetClose>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </SheetContent>
      </Sheet>
    </div>
  );
}

export default memo(NavigationMobileMenuComponent);
