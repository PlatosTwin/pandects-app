// @vitest-environment jsdom
/** The default fallback must render with or without a router above it. */
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { lazy, Suspense } from "react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ErrorBoundary } from "./ErrorBoundary";

function Boom(): never {
  throw new Error("boom");
}

// React rethrows render errors to the window (jsdom prints them) and logs
// them; both are expected here, so keep the test output readable.
const swallow = (event: ErrorEvent) => event.preventDefault();

beforeEach(() => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  window.addEventListener("error", swallow);
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.removeEventListener("error", swallow);
  vi.restoreAllMocks();
});

describe("ErrorBoundary default fallback", () => {
  it("reloads only on request after Vite reports a failed lazy import", async () => {
    const reload = vi.fn();
    vi.stubGlobal("window", Object.create(window, { location: { value: { reload } } }));
    const error = new TypeError("Import failed");
    const Page = lazy(async () => {
      const event = Object.assign(new Event("vite:preloadError", { cancelable: true }), {
        payload: error,
      });
      window.dispatchEvent(event);
      throw error;
    });
    render(
      <ErrorBoundary>
        <Suspense fallback={null}><Page /></Suspense>
      </ErrorBoundary>,
    );
    const reloadButton = await screen.findByRole("button", { name: "Reload page" });
    expect(screen.queryByText("Try again")).toBeNull();
    expect(reload).not.toHaveBeenCalled();
    fireEvent.click(reloadButton);
    expect(reload).toHaveBeenCalledTimes(1);
  });

  it("retries ordinary render errors in place even after an unrelated import failed", () => {
    window.dispatchEvent(Object.assign(new Event("vite:preloadError"), {
      payload: new TypeError("Import failed"),
    }));
    let ready = false;
    function Page() {
      if (!ready) throw new TypeError("Import failed");
      return <p>Recovered</p>;
    }
    render(<ErrorBoundary><Page /></ErrorBoundary>);
    ready = true;
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(screen.getByText("Recovered")).toBeTruthy();
  });

  it("renders with no router (the app-root boundary sits outside <BrowserRouter>)", () => {
    render(
      <ErrorBoundary scope="app-root">
        <Boom />
      </ErrorBoundary>,
    );

    expect(screen.getByRole("alert")).toBeTruthy();
    expect(screen.getByText("Something went wrong")).toBeTruthy();
    const home = screen.getByRole("link", { name: "Go home" });
    expect(home.getAttribute("href")).toBe("/");
    expect(screen.getByRole("button", { name: "Try again" })).toBeTruthy();
  });

  it("navigates client-side inside a router", () => {
    render(
      <MemoryRouter initialEntries={["/about"]}>
        <Routes>
          <Route path="/" element={<p>Home page</p>} />
          <Route
            path="/about"
            element={
              <ErrorBoundary scope="route:/about">
                <Boom />
              </ErrorBoundary>
            }
          />
        </Routes>
      </MemoryRouter>,
    );

    // A plain <a> would not move the MemoryRouter; only <Link> does.
    fireEvent.click(screen.getByRole("link", { name: "Go home" }));
    expect(screen.getByText("Home page")).toBeTruthy();
  });
});
