import { Link, useLocation } from "react-router-dom";
import { Suspense, lazy, memo, useRef } from "react";
import { LazyPandaEasterEgg } from "@/components/navigation/LazyPandaEasterEgg";
import { NavLogo } from "@/components/navigation/NavLogo";
import { useHydrated } from "@/hooks/use-hydrated";
import { useMediaQuery } from "@/hooks/use-media-query";
import { trackEvent } from "@/lib/analytics";

const NavigationDesktopMenus = lazy(
  () => import("@/components/navigation/NavigationDesktopMenus"),
);
const NavigationMobileMenu = lazy(
  () => import("@/components/navigation/NavigationMobileMenu"),
);

function DesktopNavigationFallback() {
  return (
    <div className="flex flex-1 items-center justify-between" aria-hidden="true">
      <div className="ml-[clamp(20px,4vw,65px)] hidden items-center gap-4 min-[821px]:flex min-[971px]:gap-[min(2.6vw,38px)]">
        <div className="h-9 w-12 animate-pulse rounded-md bg-muted/70" />
        <div className="h-9 w-16 animate-pulse rounded-md bg-muted/70" />
        <div className="h-9 w-12 animate-pulse rounded-md bg-muted/70" />
        <div className="h-9 w-10 animate-pulse rounded-md bg-muted/70" />
      </div>
      <div className="ml-auto flex items-center gap-1.5 min-[971px]:gap-3">
        <div className="h-9 w-16 max-[510px]:size-11 animate-pulse rounded-md bg-muted/70" />
        <div className="size-11 min-[821px]:size-9 animate-pulse rounded-md bg-muted/70" />
        <div className="hidden h-9 w-18 min-[821px]:block animate-pulse rounded-md bg-muted/70" />
      </div>
    </div>
  );
}

function MobileNavigationFallback() {
  return <div className="size-11 rounded-md bg-muted/70 min-[821px]:hidden" aria-hidden="true" />;
}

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

        {hasHydrated ? (
          <>
            <Suspense fallback={<DesktopNavigationFallback />}>
              <NavigationDesktopMenus desktop={desktop} />
            </Suspense>
            {!desktop && (
              <Suspense fallback={<MobileNavigationFallback />}>
                <NavigationMobileMenu />
              </Suspense>
            )}
          </>
        ) : (
          <>
            <DesktopNavigationFallback />
            <MobileNavigationFallback />
          </>
        )}

        <LazyPandaEasterEgg containerRef={navRef} />
      </nav>
    </header>
  );
}

export default memo(NavigationComponent);
