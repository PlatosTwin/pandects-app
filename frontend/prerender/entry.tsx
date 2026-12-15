import { renderToString } from "react-dom/server";
import { Route, Routes } from "react-router-dom";
import { StaticRouter } from "react-router-dom";
import { AppLayout } from "@/components/AppLayout";
import { AppProviders } from "@/components/AppProviders";
import { AccessGate } from "@/components/auth/AccessGate";
import { createQueryClient } from "@/lib/query-client";
import { ACCESS_GATED_PATHS } from "@/lib/lockdown";
import { PRERENDER_ROUTES } from "@shared/route-manifest.mjs";
import { PRERENDER_COMPONENTS } from "./components";

export function renderPage(pathname: string): string {
  if (!PRERENDER_ROUTES.some((route) => route.pathname === pathname)) {
    throw new Error(`Unsupported prerender path: ${pathname}`);
  }

  const queryClient = createQueryClient();
  const app = (
    <AppProviders queryClient={queryClient}>
      <StaticRouter location={pathname}>
        <Routes>
          <Route element={<AppLayout />}>
            {PRERENDER_ROUTES.map((route) => (
              <Route
                key={route.pathname}
                path={route.pathname}
                element={
                  ACCESS_GATED_PATHS.has(route.pathname) ? (
                    <AccessGate>
                      {PRERENDER_COMPONENTS[route.pathname]}
                    </AccessGate>
                  ) : (
                    PRERENDER_COMPONENTS[route.pathname]
                  )
                }
              />
            ))}
          </Route>
        </Routes>
      </StaticRouter>
    </AppProviders>
  );

  return renderToString(app);
}
