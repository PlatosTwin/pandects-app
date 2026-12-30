import { useQuery } from "@tanstack/react-query";
import { useParams } from "react-router-dom";
import { ServedHtml } from "@/components/ServedHtml";
import { ErrorState } from "@/components/StateMessage";
import { Skeleton } from "@/components/ui/skeleton";
import { usePageTitle } from "@/hooks/use-page-title";
import { yearHtml, yearTitle, type AgreementYearData } from "@/lib/agreement-page";
import { apiGet } from "@/lib/api/client";
import { keys } from "@/lib/query-keys";
import { servedPage } from "@/lib/served-page";

/** Every agreement filed in one year. nginx serves the same HTML on a first visit. */
export default function AgreementYear() {
  const { year = "" } = useParams<{ year: string }>();
  const served = servedPage(`/agreements/year/${year}`)?.html;
  const { data, error, refetch } = useQuery({
    queryKey: keys.agreements.year(year),
    queryFn: ({ signal }) => apiGet<AgreementYearData>("v1/agreement-pages", { year }, { signal }),
    enabled: !served,
    staleTime: Infinity,
  });
  usePageTitle(served || data ? yearTitle(year) : null);
  const html = served ?? (data && yearHtml(data));
  if (html) return <ServedHtml id="served-page" html={html} />;
  return (
    <div className="app-frame py-6 sm:py-9 lg:py-11">
      {error
        ? <ErrorState error={error} onRetry={() => void refetch()} />
        : (
          <div role="status" className="space-y-3">
            <span className="sr-only">Loading agreements</span>
            <Skeleton className="h-9 w-80 max-w-full" />
            <Skeleton className="h-96 w-full" />
          </div>
        )}
    </div>
  );
}
