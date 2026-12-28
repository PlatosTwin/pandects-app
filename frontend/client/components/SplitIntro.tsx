import type { ReactElement } from "react";
import "./SplitIntro.css";

/** The second column becomes a full-width tinted band on small screens. */
export function SplitIntro({ children }: { children: [ReactElement, ReactElement] }) {
  return (
    <div className="split-intro">
      <div className="app-frame split-pair">{children}</div>
    </div>
  );
}
