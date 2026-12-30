import { ServedHtml } from "@/components/ServedHtml";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { returnFocusToSection } from "@/lib/restore-focus";
import { servedPage } from "@/lib/served-page";

/** The page nginx served, when the agreement itself did not load. */
export function ServedAgreement({ html, onRetry }: { html: string; onRetry: () => void }) {
  return (
    <>
      {/* Google and Bing see this line too, because they do not call the API. It must not read like an error page. */}
      <div role="status" data-nosnippet="" className="app-frame flex items-center gap-3 py-3 text-sm text-muted-foreground">
        The full text did not load.
        <Button ref={returnFocusToSection} variant="outline" size="sm" onClick={onRetry}>Try again</Button>
      </div>
      <ServedHtml id="served-page" html={html} />
    </>
  );
}

/** Placeholder for the whole reader until the agreement arrives: the page nginx served, or blocks. */
export function ReaderSkeleton({ agreementUuid }: { agreementUuid: string }) {
  const served = servedPage(`/agreements/${agreementUuid}`);
  if (served) return <ServedHtml id="served-page" html={served.html} />;
  return (
    <div className="app-frame py-6" role="status">
      <span className="sr-only">Loading agreement</span>
      <div aria-hidden="true" className="space-y-6">
        <div className="flex h-12 items-center gap-3">
          <Skeleton className="h-6 w-24" />
          <Skeleton className="h-6 flex-1" />
        </div>
        <div className="grid gap-8 lg:grid-cols-[300px_minmax(0,1fr)]">
          <Skeleton className="hidden h-96 w-full lg:block" />
          <div className="mx-auto w-full max-w-[720px] space-y-3">
            <Skeleton className="h-4 w-2/3" />
            <Skeleton className="h-[60vh] w-full" />
          </div>
        </div>
      </div>
    </div>
  );
}
