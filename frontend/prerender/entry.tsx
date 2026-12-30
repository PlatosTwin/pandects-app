import type { ReactNode } from "react";
import { renderToString } from "react-dom/server";
import { Route, Routes } from "react-router-dom";
import { StaticRouter } from "react-router-dom";
import { AppLayout } from "@/components/AppLayout";
import { AppProviders } from "@/components/AppProviders";
import { ServedHtml } from "@/components/ServedHtml";
import { createQueryClient } from "@/lib/query-client";
import { PRERENDER_ROUTES } from "@shared/route-manifest.mjs";
import { PRERENDER_COMPONENTS } from "./components";

/** The frame of a page that nginx fills (nginx/pages.ts). The header depends on the page. */
export function renderAgreementShell(pathname: "/agreements/x" | "/agreements/year/x"): string {
  return render(pathname, <Route path="*" element={<ServedHtml id="served-page" html="" />} />);
}

export function renderPage(pathname: string): string {
  if (!PRERENDER_ROUTES.some((route) => route.pathname === pathname)) {
    throw new Error(`Unsupported prerender path: ${pathname}`);
  }

  return render(pathname, PRERENDER_ROUTES.map((route) => (
    <Route
      key={route.pathname}
      path={route.pathname}
      element={PRERENDER_COMPONENTS[route.pathname]}
    />
  )));
}

function render(pathname: string, routes: ReactNode): string {
  const queryClient = createQueryClient();
  const app = (
    <AppProviders queryClient={queryClient}>
      <StaticRouter location={pathname}>
        <Routes>
          <Route element={<AppLayout />}>
            {routes}
          </Route>
        </Routes>
      </StaticRouter>
    </AppProviders>
  );

  return renderToString(app);
}
