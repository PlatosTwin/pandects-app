import { startTransition, useEffect, useState, type ReactNode, type RefObject } from "react";
import { useMediaQuery } from "@/hooks/use-media-query";
import { afterPageLoad } from "@/lib/after-page-load";

export function LazyPandaEasterEgg({ containerRef }: { containerRef: RefObject<HTMLElement | null> }) {
  const [shortcut, setShortcut] = useState<ReactNode>(null);
  const motion = useMediaQuery("(prefers-reduced-motion: no-preference)");

  useEffect(() => {
    if (import.meta.env.VITE_DISABLE_PANDA_EASTER_EGG === "1" || !motion) return;
    let cancelled = false;
    const cancel = afterPageLoad(() => {
      if (cancelled) return;
      cancel();
      void import("./PandaShortcut")
        .then((mod) => {
          if (!cancelled) startTransition(() => setShortcut(<mod.default containerRef={containerRef} />));
        })
        .catch(() => {});
    });
    return () => {
      cancelled = true;
      cancel();
      setShortcut(null);
    };
  }, [containerRef, motion]);

  return motion ? shortcut : null;
}
