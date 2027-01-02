import { useLocation } from "react-router-dom";
import { ChevronDown, Moon, Search, Sun } from "lucide-react";
import { lazy, memo } from "react";
import { cn } from "@/lib/utils";
import { trackEvent } from "@/lib/analytics";
import {
  ABOUT_LINK,
  DOCS_LINK,
  NAV_GROUPS,
  SEARCH_LINK,
  isGroupActive,
  linkKey,
  trackedName,
  type NavLinkItem,
} from "@/components/navigation-links";
import { NavItemLink, NavLinkContent } from "@/components/NavLinkParts";
import { Button } from "@/components/ui/button";
import { AuthMenu } from "@/components/auth/AuthMenu";
import { DeferredMenu } from "./DeferredMenu";

const NavigationGroup = lazy(() => import("./NavigationGroup"));
const ThemeToggle = lazy(() =>
  import("./ThemeToggle").then((mod) => ({ default: mod.ThemeToggle })),
);

// Horizontal bar: the active item gets a 2px primary indicator flush with the
// header's bottom edge ((h-16 bar - h-9 item) / 2 = 0.875rem below the item).
const topLevelBase =
  "relative inline-flex h-9 items-center gap-1 rounded-sm text-sm font-medium text-foreground transition-colors hover:text-primary data-[state=open]:text-primary after:pointer-events-none after:absolute after:inset-x-0 after:-bottom-3.5 after:h-0.5 after:rounded-full focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background";
const topLevelActive = "after:bg-primary";

function NavigationDesktopMenusComponent({ desktop }: { desktop: boolean }) {
  const location = useLocation();
  const isActive = (link: NavLinkItem) =>
    link.kind === "internal" && location.pathname === link.to;

  const trackPrimary = (link: NavLinkItem) => () =>
    trackEvent("nav_primary_click", {
      nav_item: trackedName(link),
      from_path: location.pathname,
      to_path: linkKey(link),
    });

  const renderTopLink = (link: NavLinkItem) => (
    <NavItemLink
      key={linkKey(link)}
      link={link}
      active={isActive(link)}
      onClick={trackPrimary(link)}
      className={cn(
        topLevelBase,
        isActive(link) && topLevelActive,
        link === SEARCH_LINK && "justify-center gap-1.5 max-[510px]:size-[44px] max-[510px]:after:-bottom-2.5",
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
      <div className={cn("hidden items-center gap-4 min-[971px]:gap-[min(2.6vw,38px)]", desktop && "min-[821px]:flex")}>
        {desktop && NAV_GROUPS.map((group) => {
          const groupActive = isGroupActive(group, location.pathname);
          return (
            <DeferredMenu
              key={group.id}
              trigger={
                <button
                  type="button"
                  data-panda-target={group.pandaTarget}
                  data-active={groupActive ? "true" : undefined}
                  className={cn(topLevelBase, groupActive && topLevelActive)}
                >
                  {group.label}
                  <ChevronDown className="size-3.5" aria-hidden="true" />
                </button>
              }
            >
              {(props) => <NavigationGroup group={group} {...props} />}
            </DeferredMenu>
          );
        })}
        {renderTopLink(DOCS_LINK)}
        {renderTopLink(ABOUT_LINK)}
      </div>

      <div className="ml-auto flex items-center gap-1.5 min-[971px]:gap-3">
        {renderTopLink(SEARCH_LINK)}
        <DeferredMenu
          trigger={
            <Button
              variant="ghost"
              size="icon"
              className="size-[44px] rounded-md text-muted-foreground hover:text-foreground min-[821px]:size-9 [&_svg]:size-[18px]"
              aria-label="Theme: Light"
            >
              <Sun className="dark:hidden" aria-hidden="true" />
              <Moon className="hidden dark:block" aria-hidden="true" />
            </Button>
          }
        >
          {(props) => <ThemeToggle {...props} />}
        </DeferredMenu>
        {desktop && (
          <div className="hidden w-18 justify-end min-[821px]:flex">
            <AuthMenu />
          </div>
        )}
      </div>
    </div>
  );
}

export default memo(NavigationDesktopMenusComponent);
