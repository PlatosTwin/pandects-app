import { useLayoutEffect, useRef, useState, type MouseEvent } from "react";
import { useLocation, useNavigationType } from "react-router-dom";
import type { GroupBy } from "@/pages/account/excerpt-index";
import type { FavoriteFilters, Filter } from "./types";

interface ReturnPoint<View> {
  view: View;
  row: string;
  index: number;
  top: number;
}

type Visit<View> = Map<string, ReturnPoint<View>>;

export interface SavedReturns {
  favorites: Visit<{ filter: Filter; activeProjectId: string | null; filters: FavoriteFilters }>;
  excerpts: Visit<{ search: string; groupBy: GroupBy; selected: string[] }>;
}

const READER_LINK = 'a[href^="/agreements/"]';

// Keep filters and queries only in the current account's memory. As on Search,
// browser Back identifies the list entry and the reader's Back link names its source.
export function useSavedReturn<View>(visit: Visit<View>, ready: boolean) {
  const location = useLocation();
  const navigation = useNavigationType();
  const container = useRef<HTMLDivElement>(null);
  const [point] = useState(() => visit.get(navigation === "POP" ? location.key : location.state?.fromReader));
  useLayoutEffect(() => {
    // Forward can open the agreement again, so its Back link keeps its place. The
    // list entry does not: the person can change the filters before leaving it.
    for (const key of visit.keys()) {
      if (!point || !key.startsWith("/agreements/")) visit.delete(key);
    }
  }, [visit, point]);

  function remember(event: MouseEvent<HTMLDivElement>, view: View) {
    if (event.button !== 0 || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
    const link = (event.target as Element).closest<HTMLAnchorElement>(READER_LINK);
    const row = link?.closest<HTMLElement>("[data-saved-row]");
    if (!link || link.target === "_blank" || !row?.dataset.savedRow) return;
    const target = {
      view,
      row: row.dataset.savedRow,
      index: Array.from(row.querySelectorAll(READER_LINK)).indexOf(link),
      top: link.getBoundingClientRect().top,
    };
    visit.clear();
    visit.set(location.key, target);
    visit.set(link.pathname + link.search, target);
  }

  const restored = useRef(false);
  useLayoutEffect(() => {
    if (!point || !ready || restored.current) return;
    const frame = requestAnimationFrame(() => {
      restored.current = true;
      const rows = container.current?.querySelectorAll<HTMLElement>("[data-saved-row]");
      const row = rows && Array.from(rows).find(item => item.dataset.savedRow === point.row);
      const link = row?.querySelectorAll<HTMLAnchorElement>(READER_LINK)[point.index];
      if (!link) return;
      link.focus({ preventScroll: true });
      window.scrollBy({ top: link.getBoundingClientRect().top - point.top, behavior: "instant" });
    });
    return () => cancelAnimationFrame(frame);
  }, [point, ready]);

  return { initial: point?.view, remember, container };
}
