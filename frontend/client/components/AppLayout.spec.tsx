// @vitest-environment jsdom
import { act, cleanup, render, screen } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AppLayout } from "./AppLayout";

vi.mock("@/hooks/use-auth", () => ({ useAuth: () => ({}) }));
vi.mock("@/components/navigation/Navigation", () => ({ default: () => null }));
vi.mock("@/components/Footer", () => ({ default: () => null }));
vi.mock("@/lib/seo", () => ({ applySeoForLocation: vi.fn() }));
vi.mock("@/lib/analytics", () => ({
  installOutboundLinkTracking: () => () => {},
  sanitizeAnalyticsPath: (path: string) => path,
  trackPageview: vi.fn(),
  trackTimeOnPage: vi.fn(),
}));
vi.mock("@/lib/first-party-telemetry", () => ({
  captureAttributionOnce: vi.fn(),
  recordFirstPartyPageView: vi.fn(),
}));

function renderLayout() {
  vi.stubGlobal("scrollTo", vi.fn());
  const router = createMemoryRouter(
    [{
      element: <AppLayout />,
      children: [
        { path: "/feedback", element: <input ref={(input) => input?.focus()} /> },
        { path: "*", element: <h1>Page</h1> },
      ],
    }],
    { initialEntries: ["/", "/about"] },
  );
  render(<RouterProvider router={router} />);
  return router;
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("AppLayout navigation", () => {
  it("starts a new page at the top and moves focus to main", async () => {
    const router = renderLayout();
    expect(window.scrollTo).not.toHaveBeenCalled();
    screen.getByText("Skip to content").focus();
    await act(() => router.navigate("/support"));
    expect(window.scrollTo).toHaveBeenCalledWith({ top: 0, left: 0, behavior: "instant" });
    expect(document.activeElement).toBe(screen.getByRole("main"));
  });

  it("preserves focus set by the destination page", async () => {
    const router = renderLayout();
    await act(() => router.navigate("/feedback"));
    expect(document.activeElement).toBe(screen.getByRole("textbox"));
  });

  it("leaves history, query updates, anchors, search and reader scrolling alone", async () => {
    const router = renderLayout();
    const skip = screen.getByText("Skip to content");
    skip.focus();
    await act(() => router.navigate(-1));
    await act(() => router.navigate(1));
    await act(() => router.navigate("/about?view=data"));
    await act(() => router.navigate("/sources-methods#pipeline"));
    await act(() => router.navigate("/search"));
    await act(() => router.navigate("/agreements/test-id"));
    expect(window.scrollTo).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(skip);
  });
});
