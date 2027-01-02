import type { ReactNode } from "react";
import { ListTree, X } from "lucide-react";
import { Button } from "@/components/ui/button";

interface ReaderContentsPanelProps {
  /** Bottom of the sticky reader header; the panel pins just below it. */
  stickyBottom: number;
  onHide: () => void;
  children: ReactNode;
}

/** The desktop Contents panel beside the agreement text. */
export function ReaderContentsPanel({ stickyBottom, onHide, children }: ReaderContentsPanelProps) {
  return (
    <aside
      aria-label="Contents"
      className="sticky flex min-w-0 flex-col self-start mt-4 rounded-xl bg-(--toc-surface) pb-3 shadow-raised [--toc-surface:var(--surface-mist)] print:hidden"
      style={{
        top: `calc(${stickyBottom}px + 1rem)`,
        maxHeight: `calc(100dvh - ${stickyBottom}px - 2rem)`,
      }}
    >
      <div className="flex h-11.5 shrink-0 items-center gap-2 pr-2.5 pl-3.5">
        <ListTree className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
        <h2 className="text-sm font-semibold tracking-tight text-foreground">
          Contents
        </h2>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className="ml-auto h-8 w-8 text-muted-foreground hover:text-foreground"
          onClick={onHide}
          aria-label="Hide contents"
        >
          <X aria-hidden="true" />
        </Button>
      </div>
      <div data-toc-scroller="" className="min-h-0 overflow-y-auto overscroll-contain [overflow-anchor:none] [scrollbar-width:thin]">
        {children}
      </div>
    </aside>
  );
}
