import { useCallback, useEffect, useEffectEvent, useRef } from "react";

export const DOUBLE_CLICK_MS = 300;
export const TOUCH_LONG_PRESS_MS = 550;

/**
 * Click, double-click, touch long-press and keyboard gestures for the star.
 *
 * - A single click saves or edits after DOUBLE_CLICK_MS so a double-click can cancel it.
 * - A double-click, a touch long-press, Shift+Enter or ArrowDown opens the editor.
 * - Signed out, a click asks the user to sign in.
 */
export function useStarGestures({
  signedIn,
  onSingleClick,
  onOpenEditor,
  onLeave,
  onSignInRequired,
}: {
  signedIn: boolean;
  onSingleClick: () => void;
  onOpenEditor: () => void;
  /** The star left the page while a single click still waited for a second one. */
  onLeave: () => void;
  onSignInRequired: () => void;
}) {
  const clickTimerRef = useRef<number | null>(null);
  const clicked = useRef<Element | null>(null);
  const longPressTimerRef = useRef<number | null>(null);
  const longPressFired = useRef(false);

  const cancelPendingClick = useCallback(() => {
    if (clickTimerRef.current !== null) {
      window.clearTimeout(clickTimerRef.current);
      clickTimerRef.current = null;
    }
  }, []);

  const cancelLongPress = useCallback(() => {
    if (longPressTimerRef.current !== null) {
      window.clearTimeout(longPressTimerRef.current);
      longPressTimerRef.current = null;
    }
  }, []);

  const leave = useEffectEvent(() => {
    if (clickTimerRef.current !== null && !clicked.current?.isConnected) onLeave();
  });
  useEffect(() => () => {
    leave();
    cancelPendingClick();
    cancelLongPress();
    longPressFired.current = false;
  }, [cancelPendingClick, cancelLongPress]);

  const onClick = useCallback(
    (event: React.MouseEvent) => {
      event.preventDefault();
      event.stopPropagation();
      if (longPressFired.current) {
        longPressFired.current = false;
        // Keyboard and assistive clicks have no preceding pointer gesture.
        if (event.detail > 0) return;
      }
      if (!signedIn) {
        onSignInRequired();
        return;
      }
      if (event.detail > 1) {
        cancelPendingClick();
        return;
      }
      if (clickTimerRef.current !== null) return;
      clicked.current = event.currentTarget;
      clickTimerRef.current = window.setTimeout(() => {
        clickTimerRef.current = null;
        onSingleClick();
      }, DOUBLE_CLICK_MS);
    },
    [cancelPendingClick, onSignInRequired, onSingleClick, signedIn],
  );

  const onDoubleClick = useCallback(
    (event: React.MouseEvent) => {
      event.preventDefault();
      event.stopPropagation();
      cancelPendingClick();
      onOpenEditor();
    },
    [cancelPendingClick, onOpenEditor],
  );

  const onPointerDown = useCallback(
    (event: React.PointerEvent) => {
      // A long press may end without a click. A new press starts fresh.
      longPressFired.current = false;
      cancelLongPress();
      if (event.pointerType !== "touch") return;
      event.stopPropagation();
      longPressTimerRef.current = window.setTimeout(() => {
        longPressTimerRef.current = null;
        longPressFired.current = true;
        cancelPendingClick();
        onOpenEditor();
      }, TOUCH_LONG_PRESS_MS);
    },
    [cancelLongPress, cancelPendingClick, onOpenEditor],
  );

  const onKeyDown = useCallback(
    (event: React.KeyboardEvent) => {
      if ((event.key === "Enter" && event.shiftKey) || event.key === "ArrowDown") {
        event.preventDefault();
        event.stopPropagation();
        cancelPendingClick();
        onOpenEditor();
      }
    },
    [cancelPendingClick, onOpenEditor],
  );

  return {
    onClick,
    onDoubleClick,
    onPointerDown,
    onPointerUp: cancelLongPress,
    onPointerCancel: cancelLongPress,
    onPointerLeave: cancelLongPress,
    onKeyDown,
  };
}
