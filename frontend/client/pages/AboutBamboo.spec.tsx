// @vitest-environment jsdom
import { StrictMode } from "react";
import { renderToString } from "react-dom/server";
import { act, cleanup, fireEvent, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AboutBamboo } from "./LazyAboutBamboo";

function setDesktop(matches: boolean, allowMotion = true) {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: query.includes("prefers-reduced-motion") ? allowMotion : matches,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
}

async function visit() {
  const page = render(<StrictMode><AboutBamboo /></StrictMode>);
  await act(async () => {
    vi.advanceTimersByTime(2500);
    await vi.dynamicImportSettled();
  });
  return page;
}

async function windScene() {
  const page = await visit();
  const svg = page.container.querySelector("svg")!;
  vi.spyOn(svg, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 240, 610));
  // jsdom has no SVG layout. Put a horizontal blade under the click and
  // the other blades 200px above it, with equal lengths for comparison.
  const leaves = [...svg.querySelectorAll<SVGGElement>("[data-pivot]")];
  leaves.forEach((leaf, i) => {
    Object.assign(leaf, { getScreenCTM: () => ({ a: 1, b: 0, e: 120, f: i ? 50 : 250 }) });
  });
  const angle = (i: number) => {
    const turn = leaves[i].getAttribute("transform")!.match(/^scale\([^)]+\) rotate\((\S+)/);
    return turn ? Number(turn[1]) : 0;
  };
  const click = (clientX = 220, clientY = 250) =>
    fireEvent.click(document.body, { clientX, clientY, detail: 1 });
  const hover = (options: PointerEventInit = {}) =>
    fireEvent.pointerMove(document.body, { pointerType: "mouse", clientX: 220, clientY: 250, ...options });
  return { page, leaves, angle, click, hover };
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
  it("waits for load and a visible idle period before counting or drawing", async () => {
    const ready = vi.spyOn(document, "readyState", "get").mockReturnValue("interactive");
    const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true);
    const idle = vi.fn((_run: () => void) => 9);
    vi.stubGlobal("requestIdleCallback", idle);
    vi.stubGlobal("cancelIdleCallback", vi.fn());
    const page = await visit();
    ready.mockReturnValue("complete");
    window.dispatchEvent(new Event("load"));
    expect(idle).not.toHaveBeenCalled();
    hidden.mockReturnValue(false);
    document.dispatchEvent(new Event("visibilitychange"));
    expect(idle).toHaveBeenCalledWith(expect.any(Function));
    vi.advanceTimersByTime(5000);
    expect(localStorage.getItem("pandects.about.bamboo")).toBeNull();
    expect(page.container.childElementCount).toBe(0);
    await act(async () => {
      idle.mock.calls[0][0]();
      await vi.dynamicImportSettled();
    });
    expect(localStorage.getItem("pandects.about.bamboo")).toBe("1");
    expect(page.container.querySelector("svg")).toBeTruthy();
  });

  it("rustles lightly on a mouse pass and settles under a resting pointer", async () => {
    const { angle, hover, click, page } = await windScene();
    hover();
    for (let i = 0; i < 8; i++) {
      hover({ clientX: 220 - i });
      vi.advanceTimersByTime(16);
    }
    const flick = Math.abs(angle(0));
    expect(flick).toBeGreaterThan(1);
    expect(flick).toBeLessThan(6);
    expect(angle(1)).toBe(0);
    vi.advanceTimersByTime(2500);
    hover({ clientX: 219 });
    expect(vi.getTimerCount()).toBe(0);
    hover({ clientX: 180 });
    vi.advanceTimersByTime(128);
    expect(angle(0)).not.toBe(0);
    click();
    vi.advanceTimersByTime(128);
    expect(Math.abs(angle(0))).toBeGreaterThan(flick * 2);
    page.unmount();
    vi.advanceTimersByTime(250);
    hover();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("ignores dragging, touch, pen and passes outside the leaves", async () => {
    const { hover, leaves } = await windScene();
    const measure = vi.spyOn(leaves[0], "getScreenCTM");
    hover({ buttons: 1 });
    hover({ pointerType: "touch" });
    hover({ pointerType: "pen" });
    hover({ clientX: 251 });
    hover({ clientX: 252 });
    expect(measure).toHaveBeenCalledTimes(1);
    expect(vi.getTimerCount()).toBe(0);
    vi.advanceTimersByTime(32);
    hover();
    expect(vi.getTimerCount()).toBeGreaterThan(0);
  });

  it("bends an upright blade in the direction of each pass", async () => {
    const { leaves, angle, hover } = await windScene();
    Object.assign(leaves[0], { getScreenCTM: () => ({ a: 0, b: -1, e: 220, f: 350 }) });
    hover({ movementX: 8 });
    vi.advanceTimersByTime(128);
    expect(angle(0)).toBeGreaterThan(0);
    vi.advanceTimersByTime(2500);
    hover({ clientX: 350 });
    vi.advanceTimersByTime(32);
    hover({ movementX: -8 });
    vi.advanceTimersByTime(128);
    expect(angle(0)).toBeLessThan(0);
  });

  it("moves the closest leaf first, farther and faster, then restores the drawing", async () => {
    const { leaves, angle, click } = await windScene();
    const transforms = () => leaves.map((leaf) => leaf.getAttribute("transform"));
    const rest = transforms();
    click();
    vi.advanceTimersByTime(160);
    const near = angle(0);
    expect(near).toBeLessThan(-10);
    expect(angle(1)).toBe(0);
    vi.advanceTimersByTime(160);
    expect(angle(1)).toBeGreaterThan(near);
    expect(angle(1)).toBeLessThan(0);
    // With the same elapsed time since each wave arrived, only the
    // nearest blade has already swung back past its starting point.
    vi.advanceTimersByTime(80);
    expect(angle(0)).toBeGreaterThan(0);
    vi.advanceTimersByTime(160);
    expect(angle(1)).toBeLessThan(0);
    vi.advanceTimersByTime(2200);
    expect(transforms()).toEqual(rest);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("combines rapid clicks, including near misses, without restarting the sketch", async () => {
    const { page, angle, click } = await windScene();
    click(251);
    vi.advanceTimersByTime(80);
    const initial = angle(0);
    expect(initial).toBeLessThan(0);
    click();
    expect(angle(0)).toBe(initial);
    vi.advanceTimersByTime(96);
    expect(angle(0)).toBeLessThan(-20);
    expect(localStorage.getItem("pandects.about.bamboo")).toBe("1");
    page.unmount();
    expect(vi.getTimerCount()).toBe(0);
    click();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("pushes an upright blade away from the click and ignores text selection", async () => {
    const { leaves, angle, click } = await windScene();
    Object.assign(leaves[0], { getScreenCTM: () => ({ a: 0, b: -1, e: 100, f: 350 }) });
    const selection = window.getSelection()!;
    const text = document.createElement("span");
    text.textContent = "About";
    document.body.append(text);
    selection.selectAllChildren(text);
    click(105, 255);
    vi.advanceTimersByTime(160);
    selection.removeAllRanges();
    text.remove();
    expect(angle(0)).toBe(0);
    click(105, 255);
    vi.advanceTimersByTime(160);
    expect(angle(0)).toBeLessThan(-10);
  });

  it("ignores empty space, responds to the bare stalk and stops for reduced motion", async () => {
    const { page, angle, click, hover } = await windScene();
    click(230, 540);
    expect(vi.getTimerCount()).toBe(0);
    click(30, 540);
    vi.advanceTimersByTime(400);
    expect(angle(0)).not.toBe(0);
    setDesktop(true, false);
    page.rerender(<StrictMode><AboutBamboo /></StrictMode>);
    expect(angle(0)).toBe(0);
    hover();
    click();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("draws on the first desktop visit and every fifth visit after that per browser", async () => {
    const shown: number[] = [];
    for (let n = 1; n <= 12; n++) {
      const page = await visit();
      if (page.container.querySelector('[aria-hidden="true"] svg')) shown.push(n);
      page.unmount();
    }
    expect(shown).toEqual([1, 6, 11]);
    localStorage.clear();
    expect((await visit()).container.querySelector("svg")).toBeTruthy();
  });

  it("keeps the same sketch through a temporary change in desktop eligibility", async () => {
    const page = await visit();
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

  it("finishes the pencil outline before adding color and ends near 13 seconds", async () => {
    const { container } = await visit();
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

  it("leaves the first visit available after prerender, mobile, and a canceled mount", async () => {
    expect(renderToString(<AboutBamboo />)).toBe("");
    setDesktop(false);
    const mobile = await visit();
    expect(mobile.container.childElementCount).toBe(0);
    mobile.unmount();
    setDesktop(true);
    render(<AboutBamboo />).unmount();
    expect((await visit()).container.querySelector("svg")).toBeTruthy();
  });

  it("counts concurrent tabs inside the lock, even at the end of a cycle", async () => {
    localStorage.setItem("pandects.about.bamboo", "4");
    const callbacks = queueBrowserLocks();
    const first = await visit();
    const second = await visit();
    expect(callbacks).toHaveLength(2);
    await act(async () => {
      callbacks.forEach((callback) => callback());
      await vi.dynamicImportSettled();
    });
    expect(first.container.childElementCount).toBe(0);
    expect(second.container.querySelector("svg")).toBeTruthy();
    expect(localStorage.getItem("pandects.about.bamboo")).toBe("1");
  });

  it("does not count a visit that ends before the browser lock is granted", async () => {
    const callbacks = queueBrowserLocks();
    (await visit()).unmount();
    const active = await visit();
    await act(async () => {
      callbacks.forEach((callback) => callback());
      await vi.dynamicImportSettled();
    });
    expect(active.container.querySelector("svg")).toBeTruthy();
    expect(localStorage.getItem("pandects.about.bamboo")).toBe("1");
  });

  it.each(["getItem", "setItem"] as const)("skips the animation when storage blocks %s", async (method) => {
    vi.spyOn(Storage.prototype, method).mockImplementation(() => {
      throw new DOMException("denied", "SecurityError");
    });
    expect((await visit()).container.childElementCount).toBe(0);
  });
});
