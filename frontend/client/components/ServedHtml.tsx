import type { MouseEvent } from "react";
import { useNavigate } from "react-router-dom";
import "./served-html.css";

/** HTML from `lib/agreement-page.ts`, which escapes every value in it. */
export function ServedHtml({ html, id }: { html: string; id?: string }) {
  const navigate = useNavigate();
  const follow = (event: MouseEvent) => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const href = (event.target as Element).closest("a")?.getAttribute("href");
    if (!href?.startsWith("/")) return;
    event.preventDefault();
    void navigate(href);
  };
  return (
    // The links in it take the click and the keyboard. This only keeps them in the app.
    // eslint-disable-next-line jsx-a11y/click-events-have-key-events, jsx-a11y/no-static-element-interactions
    <div id={id} onClick={follow} suppressHydrationWarning dangerouslySetInnerHTML={{ __html: html }} />
  );
}
