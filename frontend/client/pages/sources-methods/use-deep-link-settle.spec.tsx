// @vitest-environment jsdom
import { act, cleanup, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useDeepLinkSettle } from "./use-deep-link-settle";

function Harness({ onDeepLink }: { onDeepLink: () => void }) {
  useDeepLinkSettle(onDeepLink);
  return <div id="target">Target</div>;
}

// Sets the hash without jsdom's own hashchange event; tests dispatch it.
function setHash(hash: string) {
  window.history.replaceState(null, "", `/${hash}`);
}

let scrollTo: ReturnType<typeof vi.fn>;
let targetTop: number;

beforeEach(() => {
  vi.useFakeTimers();
  scrollTo = vi.fn();
  window.scrollTo = scrollTo as unknown as typeof window.scrollTo;
  targetTop = 500;
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (
    this: HTMLElement,
  ) {
    const top = this.id === "target" ? targetTop : 0;
    return { top, height: 10, bottom: top + 10, left: 0, right: 0, width: 0, x: 0, y: top, toJSON() {} };
  });
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  window.history.replaceState(null, "", "/");
});

describe("useDeepLinkSettle", () => {
  it("jumps to the hash on load and re-scrolls while the target moves", () => {
    setHash("#target");
    const onDeepLink = vi.fn();
    render(<Harness onDeepLink={onDeepLink} />);
    act(() => vi.advanceTimersByTime(0));
    expect(onDeepLink).toHaveBeenCalledTimes(1);
    expect(scrollTo).toHaveBeenLastCalledWith({ top: 500, behavior: "auto" });

    scrollTo.mockClear();
    act(() => vi.advanceTimersByTime(250));
    expect(scrollTo).toHaveBeenCalledWith({ top: 500, behavior: "auto" });

    // Input from the reader ends the settling.
    scrollTo.mockClear();
    act(() => {
      window.dispatchEvent(new Event("wheel"));
      vi.advanceTimersByTime(1000);
    });
    expect(scrollTo).not.toHaveBeenCalled();
  });

  it("stops settling once the target is in place or after six seconds", () => {
    setHash("#target");
    render(<Harness onDeepLink={() => {}} />);
    act(() => vi.advanceTimersByTime(0));
    targetTop = 0;
    scrollTo.mockClear();
    act(() => vi.advanceTimersByTime(500));
    expect(scrollTo).not.toHaveBeenCalled();
    targetTop = 300;
    act(() => vi.advanceTimersByTime(6000));
    const calls = scrollTo.mock.calls.length;
    expect(calls).toBeGreaterThan(0);
    act(() => vi.advanceTimersByTime(2000));
    expect(scrollTo.mock.calls.length).toBe(calls);
  });

  it("animates a later hash change and ignores hashes with no target", () => {
    render(<Harness onDeepLink={() => {}} />);
    act(() => vi.advanceTimersByTime(0));
    expect(scrollTo).not.toHaveBeenCalled();

    act(() => {
      setHash("#missing");
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    });
    expect(scrollTo).not.toHaveBeenCalled();

    act(() => {
      setHash("#target");
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    });
    expect(scrollTo).toHaveBeenCalledWith({ top: 500, behavior: "smooth" });
    scrollTo.mockClear();
    act(() => vi.advanceTimersByTime(1000));
    expect(scrollTo).not.toHaveBeenCalled();
  });
});
