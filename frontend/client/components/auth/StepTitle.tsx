const focus = (node: HTMLElement | null) => node?.focus();

/**
 * The title of a step that replaces a form the person just sent. The focus was
 * in that form, so it moves here, and a screen reader reads the title. Do not
 * put it in an alert, which would read the title a second time.
 */
export function StepTitle({ children }: { children: string }) {
  return (
    <span ref={focus} tabIndex={-1} className="outline-hidden">
      {children}
    </span>
  );
}
