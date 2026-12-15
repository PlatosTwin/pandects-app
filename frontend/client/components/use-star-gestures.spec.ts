// @vitest-environment jsdom
import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DOUBLE_CLICK_MS, TOUCH_LONG_PRESS_MS, useStarGestures } from "./use-star-gestures";

function mouse(detail = 1) {
  return { detail, preventDefault: vi.fn(), stopPropagation: vi.fn() } as unknown as React.MouseEvent;
}
function pointer(pointerType: string) {
  return { pointerType, stopPropagation: vi.fn() } as unknown as React.PointerEvent;
}
function key(k: string, shiftKey = false) {
  return {
    key: k,
    shiftKey,
    preventDefault: vi.fn(),
    stopPropagation: vi.fn(),
  } as unknown as React.KeyboardEvent;
}

function setup(signedIn = true) {
  const onToggle = vi.fn();
  const onOpenEditor = vi.fn();
  const onSignInRequired = vi.fn();
  const { result, unmount } = renderHook(() =>
    useStarGestures({ signedIn, onToggle, onOpenEditor, onSignInRequired }),
  );
  return { g: () => result.current, onToggle, onOpenEditor, onSignInRequired, unmount };
}

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

describe("useStarGestures", () => {
  it("toggles once after the double-click window", () => {
    const { g, onToggle, onOpenEditor } = setup();
    act(() => g().onClick(mouse()));
    act(() => g().onClick(mouse()));
    act(() => vi.advanceTimersByTime(DOUBLE_CLICK_MS - 1));
    expect(onToggle).not.toHaveBeenCalled();
    act(() => vi.advanceTimersByTime(1));
    expect(onToggle).toHaveBeenCalledTimes(1);
    expect(onOpenEditor).not.toHaveBeenCalled();
  });

  it("opens the editor on a double-click and cancels the toggle", () => {
    const { g, onToggle, onOpenEditor } = setup();
    act(() => g().onClick(mouse(1)));
    act(() => g().onClick(mouse(2)));
    act(() => g().onDoubleClick(mouse(2)));
    act(() => vi.advanceTimersByTime(DOUBLE_CLICK_MS * 2));
    expect(onOpenEditor).toHaveBeenCalledTimes(1);
    expect(onToggle).not.toHaveBeenCalled();
  });

  it("asks a signed-out user to sign in instead of toggling", () => {
    const { g, onToggle, onSignInRequired } = setup(false);
    act(() => g().onClick(mouse()));
    act(() => vi.advanceTimersByTime(DOUBLE_CLICK_MS));
    expect(onSignInRequired).toHaveBeenCalledTimes(1);
    expect(onToggle).not.toHaveBeenCalled();
  });

  it("opens the editor on a touch long-press and swallows the click that follows", () => {
    const { g, onToggle, onOpenEditor } = setup();
    act(() => g().onPointerDown(pointer("touch")));
    act(() => vi.advanceTimersByTime(TOUCH_LONG_PRESS_MS));
    expect(onOpenEditor).toHaveBeenCalledTimes(1);
    act(() => g().onClick(mouse()));
    act(() => vi.advanceTimersByTime(DOUBLE_CLICK_MS));
    expect(onToggle).not.toHaveBeenCalled();
  });

  it("cancels the long-press when the touch ends early, and ignores the mouse", () => {
    const { g, onOpenEditor } = setup();
    act(() => g().onPointerDown(pointer("touch")));
    act(() => vi.advanceTimersByTime(TOUCH_LONG_PRESS_MS - 1));
    act(() => g().onPointerUp());
    act(() => g().onPointerDown(pointer("mouse")));
    act(() => vi.advanceTimersByTime(TOUCH_LONG_PRESS_MS * 2));
    expect(onOpenEditor).not.toHaveBeenCalled();
  });

  it("opens the editor on Shift+Enter or ArrowDown and cancels a pending toggle", () => {
    const { g, onToggle, onOpenEditor } = setup();
    act(() => g().onClick(mouse()));
    act(() => g().onKeyDown(key("Enter", true)));
    act(() => g().onKeyDown(key("ArrowDown")));
    act(() => g().onKeyDown(key("Enter")));
    act(() => vi.advanceTimersByTime(DOUBLE_CLICK_MS));
    expect(onOpenEditor).toHaveBeenCalledTimes(2);
    expect(onToggle).not.toHaveBeenCalled();
  });

  it("clears its timers on unmount", () => {
    const { g, onToggle, unmount } = setup();
    act(() => g().onClick(mouse()));
    unmount();
    vi.advanceTimersByTime(DOUBLE_CLICK_MS);
    expect(onToggle).not.toHaveBeenCalled();
  });
});
