// @vitest-environment jsdom
import { createRef } from "react";
import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LazyPandaEasterEgg } from "./LazyPandaEasterEgg";

vi.mock("@/components/navigation/PandaEasterEgg", () => ({ default: () => null }));

function renderPanda() {
  return render(<LazyPandaEasterEgg containerRef={createRef<HTMLElement>()} />);
}

describe("LazyPandaEasterEgg idle loading", () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("waits for idle with a 3000 ms timeout and cancels on unmount", () => {
    const requestIdleCallback = vi.fn(() => 11);
    const cancelIdleCallback = vi.fn();
    vi.stubGlobal("requestIdleCallback", requestIdleCallback);
    vi.stubGlobal("cancelIdleCallback", cancelIdleCallback);

    const view = renderPanda();
    expect(requestIdleCallback).toHaveBeenCalledWith(expect.any(Function), {
      timeout: 3000,
    });

    view.unmount();
    expect(cancelIdleCallback).toHaveBeenCalledWith(11);
  });

  it("falls back to a 2500 ms timer and clears it on unmount", () => {
    const setTimeoutSpy = vi.spyOn(globalThis, "setTimeout");
    const clearTimeoutSpy = vi.spyOn(globalThis, "clearTimeout");

    const view = renderPanda();
    const call = setTimeoutSpy.mock.calls.findIndex(([, delay]) => delay === 2500);
    expect(call).toBeGreaterThanOrEqual(0);
    const timerId = setTimeoutSpy.mock.results[call]!.value;

    view.unmount();
    expect(clearTimeoutSpy).toHaveBeenCalledWith(timerId);
  });
});
