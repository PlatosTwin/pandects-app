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
      className="sticky flex min-w-0 flex-col self-start border-r border-border bg-(--toc-surface) [--toc-surface:color-mix(in_srgb,hsl(var(--muted))_30%,hsl(var(--background)))] print:hidden"
      style={{
        top: `${stickyBottom}px`,
        maxHeight: `calc(100dvh - ${stickyBottom}px)`,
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
