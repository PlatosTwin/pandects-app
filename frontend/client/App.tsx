import { BrowserRouter, Route, Routes } from "react-router-dom";
import { useEffect, useState, createElement } from "react";
import { installGlobalErrorTracking } from "@/lib/analytics";
import { scheduleWhenBrowserIdle } from "@/lib/idle";
import { AppLayout } from "@/components/AppLayout";
import { AppProviders } from "@/components/AppProviders";
import { ProtectedRoute } from "@/components/auth/ProtectedRoute";
import { AccessGate } from "@/components/auth/AccessGate";
import { createQueryClient } from "@/lib/query-client";
import { ACCESS_GATED_PATHS } from "@/lib/lockdown";
import { ROUTES } from "@/lib/routes";

export const App = () => {
  const [queryClient] = useState(createQueryClient);

  useEffect(() => {
    let cleanup: () => void = () => {};
    const cancelScheduledInstall = scheduleWhenBrowserIdle(() => {
      cleanup = installGlobalErrorTracking();
    });

    return () => {
      cancelScheduledInstall();
      cleanup();
    };
  }, []);

  return (
    <AppProviders queryClient={queryClient}>
      <BrowserRouter>
        <Routes>
          <Route element={<AppLayout />}>
            {ROUTES.map((route) => {
              const element = createElement(route.component);
              return (
                <Route
                  key={route.path}
                  path={route.path}
                  element={
                    route.protected ? (
                      <ProtectedRoute>{element}</ProtectedRoute>
                    ) : ACCESS_GATED_PATHS.has(route.path) ? (
                      <AccessGate>{element}</AccessGate>
                    ) : (
                      element
                    )
                  }
                />
              );
            })}
          </Route>
        </Routes>
      </BrowserRouter>
    </AppProviders>
  );
};
