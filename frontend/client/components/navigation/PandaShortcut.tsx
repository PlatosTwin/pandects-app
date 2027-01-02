import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";

const secret = "panda";

export default function PandaShortcut({ containerRef }: { containerRef: RefObject<HTMLElement | null> }) {
  const [panda, setPanda] = useState<ReactNode>(null);
  const toggle = useRef<(() => void) | null>(null);

  useEffect(() => {
    let cancelled = false;
    let pending = false;
    let matched = 0;
    let last = 0;

    function onKeyDown(event: KeyboardEvent) {
      if (event.defaultPrevented || event.repeat || event.metaKey || event.ctrlKey || event.altKey) return;
      if (matched === 0 && event.key !== "p" && event.key !== "P") return;
      const target = event.target;
      if (
        target instanceof HTMLElement &&
        (target.isContentEditable || target.matches("input,textarea,select"))
      )
        return;
      const key = event.key.toLowerCase();
      if (!/^[a-z]$/.test(key)) return;

      // Keep only the prefix length. Ordinary typing needs no timers or imports.
      if (event.timeStamp - last >= 1000) matched = 0;
      last = event.timeStamp;
      matched = key === secret[matched] ? matched + 1 : Number(key === secret[0]);
      if (matched !== secret.length) return;
      matched = 0;
      if (document.hidden) return;
      if (toggle.current) return toggle.current();
      // Repeating the shortcut during the first download toggles it back off.
      pending = !pending;
      if (!pending) return;
      void import("./PandaEasterEgg")
        .then(({ default: Panda }) => {
          if (cancelled || !pending) return;
          pending = false;
          if (document.hidden) return;
          setPanda(<Panda containerRef={containerRef} toggleRef={toggle} />);
        })
        .catch(() => {
          pending = false;
        });
    }

    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      cancelled = true;
      window.removeEventListener("keydown", onKeyDown, true);
    };
  }, [containerRef]);

  return panda;
}
