import { PageShell } from "@/components/PageShell";
import { ErrorState } from "@/components/StateMessage";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useAgreementTrends } from "@/hooks/use-insights";
import { IndustryDynamicsPanel } from "./trends/IndustryDynamicsPanel";
import { OwnershipStructurePanel } from "./trends/OwnershipStructurePanel";

function TrendsSkeleton() {
  return (
    <div className="space-y-6">
      <Card variant="subtle">
        <CardHeader>
          <Skeleton className="h-7 w-56" />
          <Skeleton className="h-4 w-full max-w-3xl" />
        </CardHeader>
      </Card>
      {[0, 1, 2].map((index) => (
        <Card key={index} variant="subtle">
          <CardHeader>
            <Skeleton className="h-7 w-64" />
            <Skeleton className="h-4 w-full max-w-3xl" />
          </CardHeader>
          <CardContent className="space-y-3">
            <Skeleton className="h-10 w-56" />
            <Skeleton className="h-72 w-full" />
          </CardContent>
        </Card>
      ))}
    </div>
  );
}

export default function TrendsAnalyses() {
  const { data, isLoading: loading, error, apiError, refetch } = useAgreementTrends();

  return (
    <PageShell
      layout="data"
      title="Trends & Analyses"
      description={
        <span className="prose-copy">
          Charts of public and private targets, types of buyer, and target and acquirer
          industries across the dataset, most of them by filing year.
        </span>
      }
    >
      <div className="space-y-6">
        {loading ? <TrendsSkeleton /> : null}

        {!loading && error ? <ErrorState error={apiError ?? error} onRetry={() => void refetch()} /> : null}

        {!loading && !error && data ? (
          <Tabs
            defaultValue="ownership"
            // Inactive panels are [hidden]. Tailwind 4's space-y still gives
            // the active panel a bottom margin when it is not the last child;
            // Tailwind 3 did not.
            className="space-y-4 *:data-[state=active]:mb-0"
          >
            <TabsList>
              <TabsTrigger value="ownership">Ownership Structure</TabsTrigger>
              <TabsTrigger value="industry">Industry Dynamics</TabsTrigger>
            </TabsList>
            <TabsContent value="ownership" className="space-y-6">
              <OwnershipStructurePanel ownership={data.ownership} />
            </TabsContent>
            <TabsContent value="industry" className="space-y-6">
              <IndustryDynamicsPanel industries={data.industries} />
            </TabsContent>
          </Tabs>
        ) : null}
      </div>
    </PageShell>
  );
}
