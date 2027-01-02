// @vitest-environment jsdom
import { act, cleanup, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { usePipelineProgress } from "./use-pipeline-progress";

const RECTS: Record<string, { top: number; height: number }> = {
  pipeline: { top: 0, height: 600 },
  first: { top: 100, height: 20 },
  last: { top: 500, height: 20 },
};

function Harness() {
  const { firstStepRef, lastStepRef, pipelineRef, progressRef, pipelineLine } =
    usePipelineProgress();
  return (
    <div
      ref={pipelineRef}
      data-rect="pipeline"
      data-testid="pipeline"
      data-line={`${pipelineLine.top},${pipelineLine.height}`}
    >
      <div ref={progressRef} data-testid="progress" />
      <div ref={firstStepRef} data-rect="first" />
      <div ref={lastStepRef} data-rect="last" />
    </div>
  );
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (
    this: HTMLElement,
  ) {
    const rect = RECTS[this.dataset.rect ?? ""] ?? { top: 0, height: 0 };
    return { ...rect, bottom: rect.top + rect.height, left: 0, right: 0, width: 0, x: 0, y: rect.top, toJSON() {} };
  });
  Object.defineProperty(window, "innerHeight", { value: 800, configurable: true });
  Object.defineProperty(window, "scrollY", { value: 0, configurable: true, writable: true });
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("usePipelineProgress", () => {
  it("draws the line between step centers and fills it to the viewport middle", () => {
    const view = render(<Harness />);
    expect(view.getByTestId("pipeline").dataset.line).toBe("110,400");

    act(() => {
      window.dispatchEvent(new Event("scroll"));
      vi.advanceTimersByTime(20);
    });
    const progress = view.getByTestId("progress");
    // Viewport middle 400 sits (400 - 110) / 400 of the way along the line.
    expect(progress.style.transform).toBe(`scaleY(${(400 - 110) / 400})`);
    expect(progress.style.willChange).toBe("transform");

    act(() => vi.advanceTimersByTime(300));
    expect(progress.style.willChange).toBe("auto");
  });

  it("keeps one will-change timer and clears it on unmount", () => {
    const view = render(<Harness />);
    for (let i = 0; i < 5; i++) {
      act(() => {
        window.dispatchEvent(new Event("scroll"));
        vi.advanceTimersByTime(20);
      });
    }
    expect(vi.getTimerCount()).toBe(1);
    view.unmount();
    expect(vi.getTimerCount()).toBe(0);
  });
});
