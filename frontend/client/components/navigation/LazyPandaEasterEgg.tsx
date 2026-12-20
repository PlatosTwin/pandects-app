import type { RefObject } from "react";
import { useEffect, useState } from "react";
import { scheduleWhenBrowserIdle } from "@/lib/idle";

type LazyPandaProps = {
  containerRef: RefObject<HTMLElement | null>;
};

type PandaComponent = React.ComponentType<LazyPandaProps>;

export function LazyPandaEasterEgg({ containerRef }: LazyPandaProps) {
  const [Component, setComponent] = useState<PandaComponent | null>(null);

  useEffect(() => {
    if (import.meta.env.VITE_DISABLE_PANDA_EASTER_EGG === "1") return;
    let cancelled = false;

    const load = () => {
      void import("@/components/navigation/PandaEasterEgg").then((mod) => {
        if (!cancelled) {
          setComponent(() => mod.default);
        }
      });
    };

    const cancelLoad = scheduleWhenBrowserIdle(load, 3000, 2500);

    return () => {
      cancelled = true;
      cancelLoad();
    };
  }, []);

  if (!Component) return null;
  return <Component containerRef={containerRef} />;
}
