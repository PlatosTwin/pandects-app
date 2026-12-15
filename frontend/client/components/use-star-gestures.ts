import { useCallback, useEffect, useRef } from "react";

export const DOUBLE_CLICK_MS = 300;
export const TOUCH_LONG_PRESS_MS = 550;

/**
 * Click, double-click, touch long-press and keyboard gestures for the star.
 *
 * - A single click toggles, after DOUBLE_CLICK_MS so a double-click can cancel it.
 * - A double-click, a touch long-press, Shift+Enter or ArrowDown opens the editor.
 * - Signed out, a click asks the user to sign in.
 */
export function useStarGestures({
  signedIn,
  onToggle,
  onOpenEditor,
  onSignInRequired,
}: {
  signedIn: boolean;
  onToggle: () => void;
  onOpenEditor: () => void;
  onSignInRequired: () => void;
}) {
  const clickTimerRef = useRef<number | null>(null);
  const longPressTimerRef = useRef<number | null>(null);
  const pendingClickRef = useRef<boolean>(false);
  const ignoreSingleRef = useRef<boolean>(false);
  const suppressNextClickRef = useRef<boolean>(false);

  useEffect(
    () => () => {
      if (clickTimerRef.current !== null) {
        window.clearTimeout(clickTimerRef.current);
      }
      if (longPressTimerRef.current !== null) {
        window.clearTimeout(longPressTimerRef.current);
      }
    },
    [],
  );

  const cancelPendingClick = useCallback(() => {
    if (clickTimerRef.current !== null) {
      window.clearTimeout(clickTimerRef.current);
      clickTimerRef.current = null;
    }
    pendingClickRef.current = false;
  }, []);

  const cancelLongPress = useCallback(() => {
    if (longPressTimerRef.current !== null) {
      window.clearTimeout(longPressTimerRef.current);
      longPressTimerRef.current = null;
    }
  }, []);

  const onClick = useCallback(
    (event: React.MouseEvent) => {
      event.preventDefault();
      event.stopPropagation();
      if (suppressNextClickRef.current) {
        suppressNextClickRef.current = false;
        return;
      }
      if (!signedIn) {
        onSignInRequired();
        return;
      }
      if (event.detail > 1) {
        cancelPendingClick();
        return;
      }
      if (ignoreSingleRef.current) {
        // The second click of a double-click landed; the editor is already open.
        ignoreSingleRef.current = false;
        return;
      }
      if (pendingClickRef.current) return;
      pendingClickRef.current = true;
      clickTimerRef.current = window.setTimeout(() => {
        pendingClickRef.current = false;
        clickTimerRef.current = null;
        onToggle();
      }, DOUBLE_CLICK_MS);
    },
    [cancelPendingClick, onSignInRequired, onToggle, signedIn],
  );

  const onDoubleClick = useCallback(
    (event: React.MouseEvent) => {
      event.preventDefault();
      event.stopPropagation();
      cancelPendingClick();
      ignoreSingleRef.current = true;
      onOpenEditor();
    },
    [cancelPendingClick, onOpenEditor],
  );

  const onPointerDown = useCallback(
    (event: React.PointerEvent) => {
      if (event.pointerType !== "touch") return;
      event.stopPropagation();
      cancelLongPress();
      longPressTimerRef.current = window.setTimeout(() => {
        longPressTimerRef.current = null;
        suppressNextClickRef.current = true;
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
