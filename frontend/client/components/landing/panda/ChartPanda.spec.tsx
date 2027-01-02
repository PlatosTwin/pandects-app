// @vitest-environment jsdom
import { StrictMode } from "react";
import { MemoryRouter } from "react-router-dom";
import { renderToString } from "react-dom/server";
import { act, cleanup, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ChartPanda } from "./ChartPanda";
import { plan } from "./route";
import { pandaAnimator } from "./draw";
import { Panda } from "./Panda";
import { AgreementsByYear } from "../AgreementsByYear";

const key = "pandects.home.panda";

function desktop(available: boolean, motion = true) {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches:
      (available || !query.includes("min-width")) && (motion || !query.includes("prefers-reduced-motion")),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
}

async function advance() {
  await act(async () => {
    vi.advanceTimersByTime(2500);
    await vi.dynamicImportSettled();
  });
}

const page = () => (
  <StrictMode>
    <ChartPanda ready />
  </StrictMode>
);

beforeEach(() => {
  vi.useFakeTimers();
  desktop(true);
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  localStorage.clear();
});

describe("Homepage panda", () => {
  it("waits for page load and then an unhurried idle period, even for visit 15", async () => {
    localStorage.setItem(key, "14");
    const ready = vi.spyOn(document, "readyState", "get").mockReturnValue("interactive");
    const idle = vi.fn((_run: () => void) => 7);
    vi.stubGlobal("requestIdleCallback", idle);
    vi.stubGlobal("cancelIdleCallback", vi.fn());
    const view = render(page());
    await advance();
    expect(idle).not.toHaveBeenCalled();
    ready.mockReturnValue("complete");
    window.dispatchEvent(new Event("load"));
    expect(idle).toHaveBeenCalledWith(expect.any(Function));
    await advance();
    expect(localStorage.getItem(key)).toBe("14");
    expect(view.container.querySelector("svg")).toBeNull();
    await act(async () => {
      idle.mock.calls[0][0]();
      await vi.dynamicImportSettled();
    });
    expect(view.container.querySelector("svg")).toBeTruthy();
    expect(localStorage.getItem(key)).toBe("15");
  });

  it("cancels a pending idle request on navigation and ignores a late callback", async () => {
    const idle = vi.fn((_run: () => void) => 11);
    const cancel = vi.fn();
    vi.stubGlobal("requestIdleCallback", idle);
    vi.stubGlobal("cancelIdleCallback", cancel);
    const view = render(<ChartPanda ready />);
    expect(idle).toHaveBeenCalledTimes(1);
    view.unmount();
    expect(cancel).toHaveBeenCalledWith(11);
    idle.mock.calls[0][0]();
    await advance();
    expect(localStorage.getItem(key)).toBeNull();
  });

  it("waits in background tabs and cancels the fallback timer if hidden again", async () => {
    const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true);
    render(page());
    await advance();
    expect(localStorage.getItem(key)).toBeNull();
    hidden.mockReturnValue(false);
    document.dispatchEvent(new Event("visibilitychange"));
    vi.advanceTimersByTime(2499);
    expect(localStorage.getItem(key)).toBeNull();
    hidden.mockReturnValue(true);
    document.dispatchEvent(new Event("visibilitychange"));
    await advance();
    expect(localStorage.getItem(key)).toBeNull();
    hidden.mockReturnValue(false);
    document.dispatchEvent(new Event("visibilitychange"));
    await advance();
    expect(localStorage.getItem(key)).toBe("1");
  });

  it.each([0.14, 1 / 7])("draws once on the first visit (%s), then plays on 15 and 30", async (draw) => {
    const random = vi.spyOn(Math, "random").mockReturnValue(draw);
    const plays = [];
    for (let visit = 1; visit <= 31; visit++) {
      // A fresh draw on any later visit would incorrectly add a playback.
      if (visit === 2) random.mockReturnValue(0);
      const view = render(page());
      await advance();
      view.rerender(page());
      if (view.container.querySelector("svg")) plays.push(visit);
      view.unmount();
    }
    expect(plays).toEqual(draw < 1 / 7 ? [1, 15, 30] : [15, 30]);
    expect(localStorage.getItem(key)).toBe("1");
  });

  it("skips prerender, phones, reduced motion, disabled builds and canceled visits", async () => {
    expect(renderToString(page())).toBe("");
    for (const [available, motion] of [
      [false, true],
      [true, false],
    ]) {
      desktop(available, motion);
      const view = render(page());
      await advance();
      view.unmount();
    }
    desktop(true);
    render(page()).unmount();
    vi.stubEnv("VITE_DISABLE_PANDA_EASTER_EGG", "1");
    render(page());
    await advance();
    expect(localStorage.getItem(key)).toBeNull();
  });

  it("counts a homepage once across initial load, failure and retry", async () => {
    const chart = (ready: boolean, loading: boolean) => (
      <MemoryRouter>
        <AgreementsByYear
          years={ready ? [{ year: 2026, processed: 42 }] : []}
          index={0}
          total={42}
          onSelect={vi.fn()}
          loading={loading}
          retry={vi.fn()}
        />
      </MemoryRouter>
    );
    const view = render(chart(false, true));
    await advance();
    expect(localStorage.getItem(key)).toBeNull();
    view.rerender(chart(true, false));
    await advance();
    view.rerender(chart(false, false));
    await advance();
    view.rerender(chart(true, false));
    await advance();
    expect(localStorage.getItem(key)).toBe("1");
  });

  it("does not restart after a switch to reduced motion and back", async () => {
    localStorage.setItem(key, "14");
    const view = render(page());
    await advance();
    expect(view.container.querySelector("svg")).toBeTruthy();
    desktop(true, false);
    view.rerender(page());
    expect(view.container.querySelector("svg")).toBeNull();
    desktop(true);
    view.rerender(page());
    await advance();
    expect(view.container.querySelector("svg")).toBeNull();
    expect(localStorage.getItem(key)).toBe("15");
  });

  it("serializes two tabs and skips a third that closed while waiting", async () => {
    const waiting: Array<() => void> = [];
    vi.stubGlobal("navigator", {
      locks: {
        request: async (_key: string, handler: () => void) => {
          waiting.push(handler);
        },
      },
    });
    localStorage.setItem(key, "14");
    const canceled = render(page()),
      first = render(page()),
      second = render(page());
    await advance();
    canceled.unmount();
    expect(waiting).toHaveLength(3);
    await act(async () => {
      waiting.forEach((fn) => fn());
      await vi.dynamicImportSettled();
    });
    expect(first.container.querySelector("svg")).toBeTruthy();
    expect(second.container.querySelector("svg")).toBeNull();
    expect(localStorage.getItem(key)).toBe("1");
  });

  it.each(["getItem", "setItem"] as const)("skips playback if storage blocks %s", async (method) => {
    vi.spyOn(Storage.prototype, method).mockImplementation(() => {
      throw new DOMException("blocked");
    });
    vi.spyOn(Math, "random").mockReturnValue(0);
    const view = render(page());
    await advance();
    expect(view.container.querySelector("svg")).toBeNull();
  });
});

describe("Panda's fall", () => {
  // A window with room below the band, where the example deal shows.
  const windowHeight = 1150;
  const bandTop = 568;

  function play() {
    let see: (entries: { intersectionRatio: number }[]) => void = () => {};
    vi.stubGlobal("IntersectionObserver", class {
      constructor(callback: typeof see) { see = callback; }
      observe() {}
      disconnect() {}
    });
    vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
    vi.stubGlobal("innerHeight", windowHeight);
    const frames = new Map<number, FrameRequestCallback>();
    let id = 0;
    vi.stubGlobal("requestAnimationFrame", (run: FrameRequestCallback) => (frames.set(++id, run), id));
    vi.stubGlobal("cancelAnimationFrame", (frame: number) => frames.delete(frame));
    vi.spyOn(Element.prototype, "clientWidth", "get").mockReturnValue(545);
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
      if (this.className === "landing-inventory") return new DOMRect(0, bandTop, 1420, 303);
      const index = Array.from(this.parentElement!.children).indexOf(this);
      return new DOMRect(112 + index * 20, bandTop + (index === 21 ? 80 : 190), 16, 50);
    });
    const onFinish = vi.fn();
    const { container } = render(
      <div className="landing-inventory">
        <figure>
          <div className="filing-bars">{Array.from({ length: 27 }, (_, i) => <span key={i} />)}</div>
          <Panda onFinish={onFinish} />
        </figure>
      </div>,
    );
    const svg = container.querySelector("svg")!;
    let now = 0;
    return {
      svg,
      onFinish,
      see: (intersectionRatio: number) => see([{ intersectionRatio }]),
      step() {
        const due = [...frames.values()];
        frames.clear();
        now += 16;
        due.forEach((run) => run(now));
        return due.length > 0;
      },
      y: () => bandTop + Number(svg.querySelector("[data-part=flight]")!.getAttribute("transform")?.split(/[ (),]+/)[2]),
    };
  }

  it("ends below the window, not over the example deal", () => {
    const panda = play();
    panda.see(1);
    for (let i = 0; i < 1000 && panda.step(); i++);
    expect(panda.onFinish).toHaveBeenCalledOnce();
    // The last frame's center, far enough down to hide the ears as well.
    expect(panda.y()).toBeGreaterThan(windowHeight + 24);
  });

  it("pauses when the chart leaves the window, unless the panda is already falling", () => {
    const panda = play();
    panda.see(1);
    for (let i = 0; i < 20; i++) panda.step();
    panda.see(0);
    expect(panda.step()).toBe(false);
    expect(panda.svg.classList.contains("hidden")).toBe(true);
    panda.see(1);
    for (let i = 0; i < 1000 && panda.y() < bandTop + 303; i++) panda.step();
    panda.see(0);
    expect(panda.step()).toBe(true);
    expect(panda.svg.classList.contains("hidden")).toBe(false);
    for (let i = 0; i < 1000 && panda.step(); i++);
    expect(panda.onFinish).toHaveBeenCalledOnce();
  });
});

describe("Panda path", () => {
  it.each([27, 28])("uses the measured peak and the last of %i bars, then tumbles down the gap", (length) => {
    const bars = Array.from({ length }, (_, i) => ({
      x: 75 + i * 17,
      y: i === 21 ? 80 : i === 27 ? 230 : 190,
    }));
    const route = plan({ bars, floor: 301, center: 540 })!;
    expect(route.path.map((p) => p.index)).toEqual([0, 4, 7, 12, 16, 18, 21, 24, length - 1]);
    for (const p of route.path) {
      const { x, y } = route.sample(p.touch + p.plant / 2);
      expect(x).toBeCloseTo(bars[p.index].x);
      expect(y).toBeCloseTo(bars[p.index].y);
    }
    expect(route.middle.plant).toBeGreaterThan(0.17);
    expect(route.sample(route.end)).toMatchObject({ x: 540 });
    expect(route.sample(route.end).y).toBeGreaterThan(360);
    const { container } = render(<Panda onFinish={vi.fn()} />);
    const svg = container.querySelector("svg")!;
    const animate = pandaAnimator(svg);
    for (let t = 0; t <= route.end; t += 1 / 30) animate(t, route, 0.428);
    expect(svg.innerHTML).not.toMatch(/NaN|Infinity|undefined/);
    expect(svg.querySelector("[data-part=flight]")?.getAttribute("transform")).toContain("rotate");
  });
});
