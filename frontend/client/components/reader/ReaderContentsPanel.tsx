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
      className="sticky self-start overflow-y-auto rounded-xl border border-border bg-card shadow-raised print:hidden print:shadow-none"
      style={{
        top: `${stickyBottom + 12}px`,
        maxHeight: `calc(100vh - ${stickyBottom + 24}px)`,
      }}
    >
      <div className="sticky top-0 z-10 flex items-center gap-2 border-b border-border bg-card px-3 py-2">
        <ListTree className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
        <h2 className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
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
      <div className="py-2">{children}</div>
    </aside>
  );
}
