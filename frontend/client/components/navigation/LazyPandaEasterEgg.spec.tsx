// @vitest-environment jsdom
import { createRef, StrictMode } from "react";
import { act, cleanup, fireEvent, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LazyPandaEasterEgg } from "./LazyPandaEasterEgg";

function motion(allowed: boolean) {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: query.includes("no-preference") ? allowed : !allowed,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
}

function renderPanda() {
  const ref = createRef<HTMLElement>();
  return render(
    <StrictMode>
      <nav ref={ref}>
        <span data-panda-target="logo" />
        <LazyPandaEasterEgg containerRef={ref} />
      </nav>
    </StrictMode>,
  );
}

async function settle(run: () => void) {
  await act(async () => {
    run();
    await vi.dynamicImportSettled();
  });
}

function type(text: string, target: HTMLElement = document.body, start = 0) {
  for (const key of text) {
    const event = new KeyboardEvent("keydown", { key, bubbles: true });
    Object.defineProperty(event, "timeStamp", { value: start });
    fireEvent(target, event);
    start += 100;
  }
}

describe("Navigation Easter egg", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    motion(true);
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 700, 64));
  });

  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  it("waits for load and idle, then requires the shortcut before mounting the animation", async () => {
    const ready = vi.spyOn(document, "readyState", "get").mockReturnValue("interactive");
    const idle = vi.fn((_run: () => void) => 11);
    vi.stubGlobal("requestIdleCallback", idle);
    vi.stubGlobal("cancelIdleCallback", vi.fn());
    const view = renderPanda();
    await settle(() => vi.advanceTimersByTime(5000));
    expect(idle).not.toHaveBeenCalled();
    ready.mockReturnValue("complete");
    window.dispatchEvent(new Event("load"));
    expect(idle).toHaveBeenCalledWith(expect.any(Function));
    await settle(() => type("panda"));
    await settle(idle.mock.calls[0][0]);
    expect(view.container.querySelector("svg")).toBeNull();
    await settle(() => type("pPANDA"));
    const ball = view.container.querySelector("svg")!.parentElement!;
    expect(ball.style.display).toBe("block");
    await settle(() => type("panda"));
    expect(ball.style.opacity).toBe("0");
    await settle(() => type("panda"));
    expect(ball.style.opacity).toBe("1");
    view.unmount();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("ignores editable fields, modified keys, partial matches and gaps of a second", async () => {
    const view = renderPanda();
    await settle(() => vi.advanceTimersByTime(2500));
    const input = document.createElement("input");
    view.container.append(input);
    await settle(() => {
      type("panda", input);
      fireEvent.keyDown(document.body, { key: "p", metaKey: true });
      type("anda");
      type("pa");
      type("nda", document.body, 1100);
      type("pandx");
    });
    expect(view.container.querySelector("svg")).toBeNull();
    expect(vi.getTimerCount()).toBe(0);
    await settle(() => type("panda"));
    expect(view.container.querySelector("svg")).toBeTruthy();
  });

  it("cancels a pending import on a second shortcut or unmount", async () => {
    const view = renderPanda();
    await settle(() => vi.advanceTimersByTime(2500));
    await settle(() => type("pandapanda"));
    expect(view.container.querySelector("svg")).toBeNull();
    await settle(() => {
      type("panda");
      view.unmount();
    });
    expect(vi.getTimerCount()).toBe(0);
  });

  it("does no work with reduced motion, in disabled builds or after leaving", () => {
    const idle = vi.fn(() => 12);
    const cancel = vi.fn();
    vi.stubGlobal("requestIdleCallback", idle);
    vi.stubGlobal("cancelIdleCallback", cancel);
    motion(false);
    renderPanda().unmount();
    motion(true);
    vi.stubEnv("VITE_DISABLE_PANDA_EASTER_EGG", "1");
    renderPanda().unmount();
    expect(idle).not.toHaveBeenCalled();
    vi.unstubAllEnvs();
    renderPanda().unmount();
    expect(cancel).toHaveBeenCalledWith(12);
  });
});
