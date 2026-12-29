import { BrowserRouter, Route, Routes } from "react-router-dom";
import { useEffect, useState, createElement } from "react";
import { installGlobalErrorTracking } from "@/lib/analytics";
import { scheduleWhenBrowserIdle } from "@/lib/idle";
import { AppLayout } from "@/components/AppLayout";
import { AppProviders } from "@/components/AppProviders";
import { createQueryClient } from "@/lib/query-client";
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
            {ROUTES.map(({ path, component }) => (
              <Route key={path} path={path} element={createElement(component)} />
            ))}
          </Route>
        </Routes>
      </BrowserRouter>
    </AppProviders>
  );
};
