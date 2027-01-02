import { PageShell } from "@/components/PageShell";
import { PublishedFiguresNote, SlowFiguresNote } from "@/components/PublishedFiguresNote";
import { ErrorState } from "@/components/StateMessage";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useAgreementTrends } from "@/hooks/use-insights";
import { forPublishedRelease } from "@/lib/published-release";
import figures from "@/data/ownership.json";
import { IndustryDynamicsPanel } from "./trends/IndustryDynamicsPanel";
import { OwnershipStructurePanel } from "./trends/OwnershipStructurePanel";

const tabClassName =
  "h-auto min-h-11 shrink rounded-none border-b-2 border-transparent px-0 py-2 whitespace-normal tracking-tight data-[state=active]:border-vermilion data-[state=active]:bg-transparent data-[state=active]:shadow-none sm:text-base";

function TrendsSkeleton() {
  return (
    <div className="space-y-6">
      <Skeleton className="h-10 w-full max-w-sm" />
      {[0, 1, 2].map((index) => (
        <div key={index} className="chart-panel space-y-3">
          <Skeleton className="h-7 w-64" />
          <Skeleton className="h-4 w-full max-w-3xl" />
          <Skeleton className="h-72 w-full" />
        </div>
      ))}
    </div>
  );
}

export default function TrendsAnalyses() {
  const { data, isLoading: pending, error, apiError, refetch } = useAgreementTrends();
  const ownership = data?.ownership ?? forPublishedRelease(figures)?.ownership;
  const loading = pending && !ownership;

  return (
    <PageShell
      layout="data"
      title="Trends & analyses"
      description={
        <span className="prose-copy">
          Compare public and private targets, buyer types, and industry pairings in
          SEC-filed M&amp;A agreements. Each agreement counts separately. When several
          cover one deal, its reported value can appear more than once.
        </span>
      }
    >
      <div className="space-y-6">
        {loading ? <TrendsSkeleton /> : null}

        {error && !ownership ? <ErrorState error={apiError ?? error} onRetry={() => void refetch()} /> : null}
        {error && ownership && !data ? <PublishedFiguresNote /> : null}
        <SlowFiguresNote parts={[!error && ownership && !data && "figures"]} />

        {ownership ? (
          <Tabs defaultValue="ownership">
            <TabsList className="flex w-fit gap-4 rounded-none border-0 bg-transparent p-0 sm:gap-7">
              <TabsTrigger className={tabClassName} value="ownership">Ownership structure</TabsTrigger>
              <TabsTrigger className={tabClassName} value="industry" disabled={!data}>Industry dynamics</TabsTrigger>
            </TabsList>
            <TabsContent value="ownership" className="mt-4">
              <OwnershipStructurePanel ownership={ownership} />
            </TabsContent>
            <TabsContent value="industry" className="mt-4">
              {data && <IndustryDynamicsPanel industries={data.industries} />}
            </TabsContent>
          </Tabs>
        ) : null}
      </div>
    </PageShell>
  );
}
