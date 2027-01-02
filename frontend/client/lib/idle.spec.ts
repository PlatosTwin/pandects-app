// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { scheduleWhenBrowserIdle } from "./idle";

describe("scheduleWhenBrowserIdle", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("passes the timeout to requestIdleCallback and cancels by id", () => {
    const requestIdleCallback = vi.fn(() => 7);
    const cancelIdleCallback = vi.fn();
    vi.stubGlobal("requestIdleCallback", requestIdleCallback);
    vi.stubGlobal("cancelIdleCallback", cancelIdleCallback);
    const callback = vi.fn();

    const cancel = scheduleWhenBrowserIdle(callback, 1800, 800);

    expect(requestIdleCallback).toHaveBeenCalledWith(callback, {
      timeout: 1800,
    });
    cancel();
    expect(cancelIdleCallback).toHaveBeenCalledWith(7);
  });

  it("leaves optional work pending without a deadline", () => {
    const request = vi.fn(() => 8);
    const cancel = vi.fn();
    vi.stubGlobal("requestIdleCallback", request);
    vi.stubGlobal("cancelIdleCallback", cancel);
    const callback = vi.fn();
    const stop = scheduleWhenBrowserIdle(callback, null, 2500);
    expect(request).toHaveBeenCalledWith(callback);
    vi.advanceTimersByTime(5000);
    expect(callback).not.toHaveBeenCalled();
    stop();
    expect(cancel).toHaveBeenCalledWith(8);
  });

  describe("without requestIdleCallback", () => {
    it("falls back to the smaller of the timeout and 400 ms", () => {
      const callback = vi.fn();
      scheduleWhenBrowserIdle(callback, 1500);
      vi.advanceTimersByTime(399);
      expect(callback).not.toHaveBeenCalled();
      vi.advanceTimersByTime(1);
      expect(callback).toHaveBeenCalledOnce();
    });

    it("uses the given fallback delay", () => {
      const callback = vi.fn();
      scheduleWhenBrowserIdle(callback, 3000, 2500);
      vi.advanceTimersByTime(2499);
      expect(callback).not.toHaveBeenCalled();
      vi.advanceTimersByTime(1);
      expect(callback).toHaveBeenCalledOnce();
    });

    it("does not run after cancel", () => {
      const callback = vi.fn();
      const cancel = scheduleWhenBrowserIdle(callback, 1800, 800);
      cancel();
      vi.advanceTimersByTime(5000);
      expect(callback).not.toHaveBeenCalled();
    });
  });
});
