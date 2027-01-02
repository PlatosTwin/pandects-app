import { startTransition, useEffect, useRef, useState } from "react";
import { useMediaQuery } from "@/hooks/use-media-query";
import { afterPageLoad } from "@/lib/after-page-load";
import { readLocalStorage, writeLocalStorage } from "@/lib/storage";

const visitKey = "pandects.about.bamboo";
const interval = 5;
const desktop = "(min-width: 1024px) and (hover: hover) and (pointer: fine)";

export function AboutBamboo() {
  const isDesktop = useMediaQuery(desktop);
  const counted = useRef(false);
  const [Bamboo, setBamboo] = useState<typeof import("./AboutBamboo").Bamboo | null>(null);

  useEffect(() => {
    if (!isDesktop || counted.current) return;

    let cancelled = false;
    const recordVisit = () => {
      if (cancelled || counted.current || document.hidden) return;
      counted.current = true;
      cancel();

      // Remember only the position in the cycle. Zero starts visits 1, 6, 11, …
      const saved = Number(readLocalStorage(visitKey));
      const position = Number.isInteger(saved) && saved >= 0 && saved < interval ? saved : 0;
      const next = String((position + 1) % interval);
      writeLocalStorage(visitKey, next);
      // Skip the egg if storage is blocked, so it won't replay on every visit.
      if (position !== 0 || readLocalStorage(visitKey) !== next) return;
      void import("./AboutBamboo")
        .then(({ Bamboo }) => {
          startTransition(() => setBamboo(() => Bamboo));
        })
        .catch(() => {
          // A missing illustration must never interrupt the page.
        });
    };

    const cancel = afterPageLoad(() => {
      if (cancelled || counted.current) return;
      // Two newly opened About tabs can reach idle together.
      if (navigator.locks) {
        void navigator.locks.request(visitKey, recordVisit).catch(recordVisit);
      } else {
        recordVisit();
      }
    });
    return () => {
      cancelled = true;
      cancel();
    };
  }, [isDesktop]);

  // A temporary resize must neither discard the first visit nor restart it.
  return Bamboo ? <Bamboo visible={isDesktop} /> : null;
}
