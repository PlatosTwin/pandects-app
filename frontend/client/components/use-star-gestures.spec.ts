// @vitest-environment jsdom
import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DOUBLE_CLICK_MS, TOUCH_LONG_PRESS_MS, useStarGestures } from "./use-star-gestures";

function mouse(detail = 1, currentTarget = document.body) {
  return { detail, currentTarget, preventDefault: vi.fn(), stopPropagation: vi.fn() } as unknown as React.MouseEvent;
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
  const onSingleClick = vi.fn();
  const onOpenEditor = vi.fn();
  const onLeave = vi.fn();
  const onSignInRequired = vi.fn();
  const { result, unmount } = renderHook(() =>
    useStarGestures({ signedIn, onSingleClick, onOpenEditor, onLeave, onSignInRequired }),
  );
  return { g: () => result.current, onSingleClick, onOpenEditor, onLeave, onSignInRequired, unmount };
}

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

describe("useStarGestures", () => {
  it("fires once after the double-click window", () => {
    const { g, onSingleClick, onOpenEditor } = setup();
    act(() => g().onClick(mouse()));
    act(() => g().onClick(mouse()));
    act(() => vi.advanceTimersByTime(DOUBLE_CLICK_MS - 1));
    expect(onSingleClick).not.toHaveBeenCalled();
    act(() => vi.advanceTimersByTime(1));
    expect(onSingleClick).toHaveBeenCalledTimes(1);
    expect(onOpenEditor).not.toHaveBeenCalled();
  });

  it("opens the editor on double-click and accepts the next independent click", () => {
    const { g, onSingleClick, onOpenEditor } = setup();
    act(() => g().onClick(mouse(1)));
    act(() => g().onClick(mouse(2)));
    act(() => g().onDoubleClick(mouse(2)));
    act(() => vi.advanceTimersByTime(DOUBLE_CLICK_MS * 2));
    expect(onOpenEditor).toHaveBeenCalledTimes(1);
    expect(onSingleClick).not.toHaveBeenCalled();
    act(() => g().onClick(mouse(1)));
    act(() => vi.advanceTimersByTime(DOUBLE_CLICK_MS));
    expect(onSingleClick).toHaveBeenCalledTimes(1);
  });

  it("asks a signed-out user to sign in instead of toggling", () => {
    const { g, onSingleClick, onSignInRequired } = setup(false);
    act(() => g().onClick(mouse()));
    act(() => vi.advanceTimersByTime(DOUBLE_CLICK_MS));
    expect(onSignInRequired).toHaveBeenCalledTimes(1);
    expect(onSingleClick).not.toHaveBeenCalled();
  });

  it("opens the editor on a touch long-press and swallows the click that follows", () => {
    const { g, onSingleClick, onOpenEditor } = setup();
    act(() => g().onPointerDown(pointer("touch")));
    act(() => vi.advanceTimersByTime(TOUCH_LONG_PRESS_MS));
    expect(onOpenEditor).toHaveBeenCalledTimes(1);
    act(() => g().onClick(mouse()));
    act(() => vi.advanceTimersByTime(DOUBLE_CLICK_MS));
    expect(onSingleClick).not.toHaveBeenCalled();
  });

  it.each(["touch", "mouse", "keyboard"])("accepts a new %s gesture after a long-press with no click", (type) => {
    const { g, onSingleClick, onOpenEditor } = setup();
    act(() => g().onPointerDown(pointer("touch")));
    act(() => vi.advanceTimersByTime(TOUCH_LONG_PRESS_MS));
    act(() => g().onPointerUp());
    expect(onOpenEditor).toHaveBeenCalledTimes(1);
    if (type === "keyboard") {
      act(() => g().onClick(mouse(0)));
    } else {
      act(() => g().onPointerDown(pointer(type)));
      act(() => g().onPointerUp());
      act(() => g().onClick(mouse()));
    }
    act(() => vi.advanceTimersByTime(DOUBLE_CLICK_MS));
    expect(onSingleClick).toHaveBeenCalledTimes(1);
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

  it("opens the editor on Shift+Enter or ArrowDown and cancels a pending click", () => {
    const { g, onSingleClick, onOpenEditor } = setup();
    act(() => g().onClick(mouse()));
    act(() => g().onKeyDown(key("Enter", true)));
    act(() => g().onKeyDown(key("ArrowDown")));
    act(() => g().onKeyDown(key("Enter")));
    act(() => vi.advanceTimersByTime(DOUBLE_CLICK_MS));
    expect(onOpenEditor).toHaveBeenCalledTimes(2);
    expect(onSingleClick).not.toHaveBeenCalled();
  });

  it.each([true, false])("clears its timers on unmount, and passes a waiting click on only when the star is gone (still there: %s)", there => {
    const { g, onSingleClick, onLeave, unmount } = setup();
    act(() => g().onClick(mouse(1, there ? document.body : document.createElement("button"))));
    unmount();
    vi.advanceTimersByTime(DOUBLE_CLICK_MS);
    expect(onSingleClick).not.toHaveBeenCalled();
    expect(onLeave).toHaveBeenCalledTimes(there ? 0 : 1);
  });
});
