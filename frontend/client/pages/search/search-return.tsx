import { useEffect, useLayoutEffect, useRef, useState, type MouseEvent, type ReactNode } from "react";
import { useLocation, useNavigationType } from "react-router-dom";

interface ReturnPoint {
  key: string;
  search: string;
  reader: string;
  index: number;
  top: number;
  expanded: Set<string>;
}

// Remember one trip to the reader in this tab. No result state in shared URLs or storage.
let lastVisit: ReturnPoint | null = null;

export function useSearchReturn() {
  const location = useLocation();
  const navigation = useNavigationType();
  const [entryKey] = useState(location.key);
  const [point] = useState(() => {
    if (!lastVisit || lastVisit.search !== location.search) return null;
    const browserBack = navigation === "POP" && location.key === lastVisit.key;
    const readerBack = location.state?.fromReader === lastVisit.reader;
    return browserBack || readerBack ? lastVisit : null;
  });

  useEffect(() => {
    // Keep a trip that brought the person back: Forward opens the agreement again.
    if (point) return;
    lastVisit = null;
    window.scrollTo({ top: 0, left: 0 });
  }, [point]);

  return entryKey === location.key ? point : null;
}

function readerLinks(container: HTMLElement, reader: string) {
  return Array.from(container.querySelectorAll<HTMLAnchorElement>('a[href^="/agreements/"]'))
    .filter((link) => link.pathname + link.search === reader);
}

/** Mount inside the results Suspense boundary so the actual rows exist before restoring focus. */
export function SearchReturn({ returnPoint, children }: {
  returnPoint: ReturnPoint | null;
  children: ReactNode;
}) {
  const location = useLocation();
  const results = useRef<HTMLDivElement>(null);

  const remember = (event: MouseEvent<HTMLDivElement>) => {
    if (event.button !== 0 || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
    const link = (event.target as Element).closest<HTMLAnchorElement>('a[href^="/agreements/"]');
    if (!link || link.target === "_blank") return;
    const reader = link.pathname + link.search;
    const expanded = event.currentTarget.querySelectorAll<HTMLElement>("[data-expanded-result]");
    // A saved passage opens from a portal. Restore its in-page heading instead.
    const links = readerLinks(event.currentTarget, reader);
    const index = Math.max(0, links.indexOf(link));
    lastVisit = {
      key: location.key,
      search: location.search,
      reader,
      index,
      top: (links[index] ?? link).getBoundingClientRect().top,
      expanded: new Set(Array.from(expanded, (item) => item.dataset.expandedResult!)),
    };
  };

  useLayoutEffect(() => {
    if (!returnPoint) return;
    // Let the table measure visible columns and open its detail rows first.
    let marked: HTMLElement | null = null;
    const frame = requestAnimationFrame(() => {
      if (!results.current) return;
      const links = readerLinks(results.current, returnPoint.reader);
      const original = links[returnPoint.index];
      const link = original?.getClientRects().length ? original : links.find((item) => item.getClientRects().length);
      if (!link) return;
      marked = link.closest<HTMLElement>("[data-search-row]") ?? link.closest("tr");
      marked?.setAttribute("data-returned", "");
      link.focus({ preventScroll: true });
      window.scrollBy({ top: link.getBoundingClientRect().top - returnPoint.top, behavior: "instant" });
    });
    return () => {
      cancelAnimationFrame(frame);
      marked?.removeAttribute("data-returned");
    };
  }, [returnPoint]);

  return <div ref={results} onClickCapture={remember}>{children}</div>;
}
