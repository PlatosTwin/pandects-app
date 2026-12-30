import { useLayoutEffect, useRef } from "react";

/**
 * The title of a step that replaces a form the person just sent. The focus was
 * in that form, so it moves here, and a screen reader reads the title. The
 * browser title names the step until it closes.
 */
export function StepTitle({ children }: { children: string }) {
  const ref = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => {
    ref.current?.focus();
    const pageTitle = document.title;
    document.title = `${children} | Pandects`;
    return () => {
      document.title = pageTitle;
    };
  }, [children]);
  return (
    <span ref={ref} tabIndex={-1} className="outline-hidden">
      {children}
    </span>
  );
}
