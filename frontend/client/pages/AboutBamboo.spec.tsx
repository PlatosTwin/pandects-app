// @vitest-environment jsdom
import { StrictMode } from "react";
import { renderToString } from "react-dom/server";
import { act, cleanup, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AboutBamboo } from "./AboutBamboo";

function setDesktop(matches: boolean) {
  vi.stubGlobal("matchMedia", () => ({
    matches,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
}

function visit() {
  const page = render(<StrictMode><AboutBamboo /></StrictMode>);
  act(() => vi.advanceTimersToNextFrame());
  return page;
}

function queueBrowserLocks() {
  const callbacks: Array<() => void> = [];
  vi.stubGlobal("navigator", {
    locks: {
      request: async (_key: string, callback: () => void) => { callbacks.push(callback); },
    },
  });
  return callbacks;
}

beforeEach(() => {
  vi.useFakeTimers();
  setDesktop(true);
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  localStorage.clear();
});

describe("About bamboo", () => {
  it("draws on the first desktop visit and every fifth visit after that per browser", () => {
    const shown: number[] = [];
    for (let n = 1; n <= 12; n++) {
      const page = visit();
      if (page.container.querySelector('[aria-hidden="true"] svg')) shown.push(n);
      page.unmount();
    }
    expect(shown).toEqual([1, 6, 11]);
    localStorage.clear();
    expect(visit().container.querySelector("svg")).toBeTruthy();
  });

  it("keeps the same sketch through a temporary change in desktop eligibility", () => {
    const page = visit();
    const sketch = page.container.querySelector("svg");
    expect(sketch).toBeTruthy();
    setDesktop(false);
    page.rerender(<StrictMode><AboutBamboo /></StrictMode>);
    expect(page.container.firstElementChild?.classList.contains("invisible")).toBe(true);
    setDesktop(true);
    page.rerender(<StrictMode><AboutBamboo /></StrictMode>);
    act(() => vi.advanceTimersToNextFrame());
    expect(page.container.firstElementChild?.classList.contains("invisible")).toBe(false);
    expect(page.container.querySelector("svg")).toBe(sketch);
    expect(localStorage.getItem("pandects.about.bamboo")).toBe("1");
  });

  it("finishes the pencil outline before adding color and ends near 13 seconds", () => {
    const { container } = visit();
    let pencilEnd = 0;
    let paintStart = Infinity;
    let paintEnd = 0;
    for (const path of container.querySelectorAll<SVGPathElement>(".trace")) {
      const start = parseFloat(path.style.getPropertyValue("--start"));
      const duration = parseFloat(path.style.getPropertyValue("--duration"));
      if (path.closest(".pencil")) {
        // A dash starts afresh at every move, drawing disconnected tips at once.
        expect(path.getAttribute("d")?.match(/m/gi)).toHaveLength(1);
        pencilEnd = Math.max(pencilEnd, start + duration);
      } else {
        paintStart = Math.min(paintStart, start);
        paintEnd = Math.max(paintEnd, start + duration);
      }
    }
    expect(pencilEnd).toBeGreaterThan(0);
    expect(paintStart).toBeGreaterThan(pencilEnd);
    expect(paintEnd).toBeGreaterThan(12_500);
    expect(paintEnd).toBeLessThan(13_500);
  });

  it("leaves the first visit available after prerender, mobile, and a canceled mount", () => {
    expect(renderToString(<AboutBamboo />)).toBe("");
    setDesktop(false);
    const mobile = visit();
    expect(mobile.container.childElementCount).toBe(0);
    mobile.unmount();
    setDesktop(true);
    render(<AboutBamboo />).unmount();
    expect(visit().container.querySelector("svg")).toBeTruthy();
  });

  it("counts concurrent tabs inside the lock, even at the end of a cycle", () => {
    localStorage.setItem("pandects.about.bamboo", "4");
    const callbacks = queueBrowserLocks();
    const first = visit();
    const second = visit();
    expect(callbacks).toHaveLength(2);
    act(() => callbacks.forEach((callback) => callback()));
    expect(first.container.childElementCount).toBe(0);
    expect(second.container.querySelector("svg")).toBeTruthy();
    expect(localStorage.getItem("pandects.about.bamboo")).toBe("1");
  });

  it("does not count a visit that ends before the browser lock is granted", () => {
    const callbacks = queueBrowserLocks();
    visit().unmount();
    const active = visit();
    act(() => callbacks.forEach((callback) => callback()));
    expect(active.container.querySelector("svg")).toBeTruthy();
    expect(localStorage.getItem("pandects.about.bamboo")).toBe("1");
  });

  it.each(["getItem", "setItem"] as const)("skips the animation when storage blocks %s", (method) => {
    vi.spyOn(Storage.prototype, method).mockImplementation(() => {
      throw new DOMException("denied", "SecurityError");
    });
    expect(visit().container.childElementCount).toBe(0);
  });
});
