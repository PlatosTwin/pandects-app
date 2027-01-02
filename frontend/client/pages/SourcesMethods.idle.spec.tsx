// @vitest-environment jsdom
// The metrics tables load when the browser is idle. jsdom has no
// IntersectionObserver, so the page asks for them right after mount.
import { cleanup, render } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import SourcesMethods from "./SourcesMethods";

function renderPage() {
  return render(
    <MemoryRouter initialEntries={["/sources-methods"]}>
      <SourcesMethods />
    </MemoryRouter>,
  );
}

describe("SourcesMethods metrics loading", () => {
  beforeEach(() => {
    window.matchMedia = ((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
      dispatchEvent: () => false,
    })) as unknown as typeof window.matchMedia;
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("waits for idle with an 1800 ms timeout and cancels on unmount", () => {
    const requestIdleCallback = vi.fn(() => 23);
    const cancelIdleCallback = vi.fn();
    vi.stubGlobal("requestIdleCallback", requestIdleCallback);
    vi.stubGlobal("cancelIdleCallback", cancelIdleCallback);

    const view = renderPage();
    expect(requestIdleCallback).toHaveBeenCalledWith(expect.any(Function), {
      timeout: 1800,
    });

    view.unmount();
    expect(cancelIdleCallback).toHaveBeenCalledWith(23);
  });

  it("falls back to an 800 ms timer and clears it on unmount", () => {
    const setTimeoutSpy = vi.spyOn(globalThis, "setTimeout");
    const clearTimeoutSpy = vi.spyOn(globalThis, "clearTimeout");

    const view = renderPage();
    const call = setTimeoutSpy.mock.calls.findIndex(([, delay]) => delay === 800);
    expect(call).toBeGreaterThanOrEqual(0);
    const timerId = setTimeoutSpy.mock.results[call]!.value;

    view.unmount();
    expect(clearTimeoutSpy).toHaveBeenCalledWith(timerId);
  });
});
