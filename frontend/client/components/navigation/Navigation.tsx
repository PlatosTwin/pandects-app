import { Link, useLocation } from "react-router-dom";
import { lazy, memo, useRef } from "react";
import { Menu } from "lucide-react";
import { Button } from "@/components/ui/button";
import { DeferredMenu } from "./DeferredMenu";
import NavigationDesktopMenus from "./NavigationDesktopMenus";
import { LazyPandaEasterEgg } from "@/components/navigation/LazyPandaEasterEgg";
import { NavLogo } from "@/components/navigation/NavLogo";
import { useHydrated } from "@/hooks/use-hydrated";
import { useMediaQuery } from "@/hooks/use-media-query";
import { trackEvent } from "@/lib/analytics";

const NavigationMobileMenu = lazy(
  () => import("@/components/navigation/NavigationMobileMenu"),
);

function NavigationComponent() {
  const location = useLocation();
  const navRef = useRef<HTMLElement | null>(null);
  const hasHydrated = useHydrated();
  const desktop = useMediaQuery("(min-width: 821px)");

  return (
    <header className="sticky top-0 z-50 w-full print:hidden border-b border-border bg-background/95 backdrop-blur-sm supports-backdrop-filter:bg-background/90">
      <nav
        ref={navRef}
        aria-label="Primary"
        className="app-frame relative z-0 flex h-16 items-center justify-between"
      >
        <Link
          to="/"
          aria-label="Pandects home"
          className="flex shrink-0 items-center gap-[9px] rounded-md focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background"
          onClick={() =>
            trackEvent("logo_click", {
              from_path: location.pathname,
              to_path: "/",
            })
          }
        >
          <NavLogo pandaTarget="logo" />
          <span
            data-panda-target="brand"
            className="text-[21px] leading-none font-[650] tracking-[-0.055em] text-foreground min-[701px]:text-[23px]"
          >
            Pandects
          </span>
        </Link>

        <NavigationDesktopMenus desktop={!hasHydrated || desktop} />
        {!desktop && (
          <div className="flex items-center min-[821px]:hidden">
            <DeferredMenu
              popup="dialog"
              trigger={
                <Button variant="ghost" size="icon" className="size-11 [&_svg]:size-5" aria-label="Open menu">
                  <Menu className="h-5 w-5" aria-hidden="true" />
                </Button>
              }
            >
              {(props) => <NavigationMobileMenu {...props} />}
            </DeferredMenu>
          </div>
        )}

        <LazyPandaEasterEgg containerRef={navRef} />
      </nav>
    </header>
  );
}

export default memo(NavigationComponent);
