import { Component, type ErrorInfo, type ReactNode } from "react";
import { Link, useInRouterContext } from "react-router-dom";
import { StatusPage } from "@/components/StatusPage";
import { Button } from "@/components/ui/button";
import { trackEvent } from "@/lib/analytics";
import { logger } from "@/lib/logger";

// Vite rethrows the same error after dispatching this event. React.lazy
// caches that rejection, so resetting the boundary cannot retry the import.
const failedImports = new WeakSet<Error>();
if (typeof window !== "undefined") {
  window.addEventListener("vite:preloadError", ({ payload }) => {
    if (payload instanceof Error) failedImports.add(payload);
  });
}

interface RecoveryProps {
  error: Error;
  reset: () => void;
}

export function ErrorRecoveryButton({ error, reset }: RecoveryProps) {
  return failedImports.has(error) ? (
    <Button onClick={() => window.location.reload()}>Reload page</Button>
  ) : (
    <Button onClick={reset}>Try again</Button>
  );
}

interface ErrorBoundaryProps {
  children: ReactNode;
  fallback?: (args: RecoveryProps) => ReactNode;
  scope?: string;
}

interface ErrorBoundaryState {
  error: Error | null;
}

export class ErrorBoundary extends Component<
  ErrorBoundaryProps,
  ErrorBoundaryState
> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    const scope = this.props.scope ?? "unknown";
    logger.error(`ErrorBoundary[${scope}] caught:`, error, info.componentStack);
    trackEvent("react_error", {
      scope,
      message: error.message?.slice(0, 200) ?? "unknown",
      name: error.name ?? "Error",
    });
  }

  reset = () => {
    this.setState({ error: null });
  };

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;

    if (this.props.fallback) {
      return this.props.fallback({ error, reset: this.reset });
    }

    return <DefaultErrorFallback error={error} reset={this.reset} />;
  }
}

function DefaultErrorFallback({ error, reset }: RecoveryProps) {
  const isDev = import.meta.env.DEV;
  // The app-root boundary sits outside <BrowserRouter>, where <Link> would
  // throw while drawing this fallback; a plain link (full reload) is the
  // right recovery there anyway.
  const inRouter = useInRouterContext();
  return (
    <StatusPage
      role="alert"
      title="Something went wrong"
      description={failedImports.has(error)
        ? "Part of this page failed to load. Reload the page to try again."
        : "An unexpected error interrupted this page. You can try again, or head back to the home page."}
      actions={
        <>
          <ErrorRecoveryButton error={error} reset={reset} />
          <Button asChild variant="outline">
            {inRouter ? <Link to="/">Go home</Link> : <a href="/">Go home</a>}
          </Button>
        </>
      }
    >
      {isDev ? (
        <pre className="mt-6 max-h-48 overflow-auto rounded-md bg-muted/60 p-3 text-xs text-foreground/80">
          {error.name}: {error.message}
        </pre>
      ) : null}
    </StatusPage>
  );
}
