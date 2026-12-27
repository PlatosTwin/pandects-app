import { useLocation } from "react-router-dom";
import { ChevronDown, Search } from "lucide-react";
import { Fragment, Suspense, lazy, memo } from "react";
import { cn } from "@/lib/utils";
import { trackEvent } from "@/lib/analytics";
import {
  ABOUT_LINK,
  DOCS_LINK,
  NAV_GROUPS,
  SEARCH_LINK,
  isGroupActive,
  linkKey,
  type NavLinkItem,
} from "@/components/navigation-links";
import { NavItemLink, NavLinkContent } from "@/components/NavLinkParts";
import { ThemeToggle } from "@/components/navigation/ThemeToggle";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";

const AuthMenu = lazy(() =>
  import("@/components/auth/AuthMenu").then((mod) => ({ default: mod.AuthMenu })),
);

function AuthMenuFallback() {
  return (
    <div className="h-9 w-20 animate-pulse rounded-md bg-muted/70" aria-hidden="true" />
  );
}

// Horizontal bar: the active item gets a 2px primary indicator flush with the
// header's bottom edge ((h-16 bar - h-9 item) / 2 = 0.875rem below the item).
const topLevelBase =
  "relative inline-flex h-9 items-center gap-1 rounded-sm text-sm font-medium text-foreground transition-colors hover:text-primary data-[state=open]:text-primary after:pointer-events-none after:absolute after:inset-x-0 after:-bottom-3.5 after:h-0.5 after:rounded-full focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background";
const topLevelActive = "after:bg-primary";

function NavigationDesktopMenusComponent() {
  const location = useLocation();
  const isActive = (link: NavLinkItem) =>
    link.kind === "internal" && location.pathname === link.to;

  const track = (event: string, link: NavLinkItem) => () =>
    trackEvent(event, {
      nav_item: link.label,
      from_path: location.pathname,
      to_path: linkKey(link),
    });

  const renderTopLink = (link: NavLinkItem) => (
    <NavItemLink
      key={linkKey(link)}
      link={link}
      active={isActive(link)}
      onClick={track("nav_primary_click", link)}
      className={cn(
        topLevelBase,
        isActive(link) && topLevelActive,
        link === SEARCH_LINK && "justify-center gap-1.5 max-[510px]:size-11 max-[510px]:after:-bottom-2.5",
      )}
    >
      {link === SEARCH_LINK ? (
        <>
          <Search className="size-4" aria-hidden="true" />
          <span className="max-[510px]:sr-only">{link.label}</span>
        </>
      ) : (
        <NavLinkContent link={link} />
      )}
    </NavItemLink>
  );

  return (
    <div className="flex flex-1 items-center justify-between gap-4 min-[821px]:ml-[clamp(20px,4vw,65px)]">
      <div className="hidden items-center gap-4 min-[821px]:flex min-[971px]:gap-[min(2.6vw,38px)]">
        {NAV_GROUPS.map((group) => {
          const groupActive = isGroupActive(group, location.pathname);
          return (
            <DropdownMenu key={group.id} modal={false}>
              <DropdownMenuTrigger asChild>
                <button
                  type="button"
                  data-panda-target={group.pandaTarget}
                  data-active={groupActive ? "true" : undefined}
                  className={cn(topLevelBase, groupActive && topLevelActive)}
                >
                  {group.label}
                  <ChevronDown className="size-3.5" aria-hidden="true" />
                </button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="start" className="max-h-[var(--radix-dropdown-menu-content-available-height)] w-52 overflow-y-auto rounded-lg">
                {group.links.map((link) => (
                  <Fragment key={linkKey(link)}>
                    <DropdownMenuItem asChild>
                      <NavItemLink
                        link={link}
                        active={isActive(link)}
                        onClick={track("nav_data_click", link)}
                        className={cn(
                          "min-h-9 cursor-pointer items-center gap-2 px-3",
                          isActive(link)
                            ? "bg-primary/10 font-medium text-primary"
                            : "text-foreground",
                        )}
                      />
                    </DropdownMenuItem>
                    {link.dividerAfter && <DropdownMenuSeparator className="mx-2 my-1.5 bg-border" />}
                  </Fragment>
                ))}
              </DropdownMenuContent>
            </DropdownMenu>
          );
        })}
        {renderTopLink(DOCS_LINK)}
        {renderTopLink(ABOUT_LINK)}
      </div>

      <div className="ml-auto flex items-center gap-1.5 min-[971px]:gap-3">
        {renderTopLink(SEARCH_LINK)}
        <ThemeToggle />
        <div className="hidden min-[821px]:block">
          <Suspense fallback={<AuthMenuFallback />}>
            <AuthMenu />
          </Suspense>
        </div>
      </div>
    </div>
  );
}

export default memo(NavigationDesktopMenusComponent);
