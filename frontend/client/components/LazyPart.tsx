import { Suspense, type ReactNode } from "react";

import { ErrorBoundary, ErrorRecoveryButton } from "@/components/ErrorBoundary";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/utils";

/**
 * A chart or table whose code loads on its own. While it loads, a placeholder
 * holds its space. If the code does not load, the message stays in that space
 * and the rest of the page keeps working.
 */
export function LazyPart({ name, className, fallback, children }: {
  /** Starts the message, for example "This chart". */
  name: string;
  /** Height of the part, shared by the placeholder and the message. */
  className: string;
  fallback?: ReactNode;
  children: ReactNode;
}) {
  return (
    <ErrorBoundary
      scope="lazy-part"
      fallback={(recovery) => (
        <div
          role="alert"
          className={cn(
            "flex w-full flex-col items-center justify-center gap-3 rounded-md border border-border p-4 text-center text-sm text-muted-foreground",
            className,
          )}
        >
          <p>{name} could not load.</p>
          <ErrorRecoveryButton {...recovery} />
        </div>
      )}
    >
      <Suspense fallback={fallback ?? <Skeleton className={cn("w-full", className)} />}>
        {children}
      </Suspense>
    </ErrorBoundary>
  );
}
