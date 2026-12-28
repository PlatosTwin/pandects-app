import type { ReactElement } from "react";
import "./SplitIntro.css";

/** The second column becomes a full-width tinted band on small screens. */
export function SplitIntro({ children, standalone = false }: {
  children: [ReactElement, ReactElement];
  standalone?: boolean;
}) {
  return (
    <div className={standalone ? "split-intro split-standalone" : "split-intro"}>
      <div className="app-frame split-pair">{children}</div>
    </div>
  );
}
