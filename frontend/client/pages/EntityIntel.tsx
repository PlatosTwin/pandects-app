import type { ReactNode } from "react";
import { Link, useParams } from "react-router-dom";
import type { EntityKind, EntityProfile } from "@shared/entities";
import { PageShell } from "@/components/PageShell";
import { ErrorState } from "@/components/StateMessage";
import { StatusPage } from "@/components/StatusPage";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { useEntityProfile } from "@/hooks/use-entities";
import { isApiError } from "@/lib/api/client";
import { formatCompactCurrencyValue, formatCount } from "@/lib/format-utils";
import { EntityDeals } from "./intel/EntityDeals";
import { EntityRanking } from "./intel/EntityRanking";
import { EntityYears } from "./intel/EntityYears";
import { ROLE_LABELS } from "./intel/labels";
import "./intel/intel.css";

const KIND_TITLES: Record<EntityKind, string> = { company: "Company intel", firm: "Firm intel" };

function isKind(value: string | undefined): value is EntityKind {
  return value === "company" || value === "firm";
}

/** Ends a list of names with one period, also when the last name brings its own. */
const sentence = (text: string) => (text.endsWith(".") ? text : `${text}.`);

function NoProfile() {
  return (
    <StatusPage
      title="No intel page for this name"
      description="Pages cover law firms and companies with enough deals in Pandects."
      actions={
        <Button asChild>
          <Link to="/search?mode=transactions">Browse deals</Link>
        </Button>
      }
    />
  );
}

export default function EntityIntel() {
  const { kind, slug } = useParams();
  if (!isKind(kind) || !slug) return <NoProfile />;
  return <Profile key={`${kind}/${slug}`} kind={kind} slug={slug} />;
}

function Profile({ kind, slug }: { kind: EntityKind; slug: string }) {
  const { data, error, refetch } = useEntityProfile(kind, slug);
  if (error && isApiError(error) && error.status === 404) return <NoProfile />;

  return (
    <PageShell
      layout="data"
      eyebrow={KIND_TITLES[kind]}
      title={data?.name ?? <Skeleton className="h-10 w-72 max-w-full" />}
      description={
        <span className="prose-copy">
          {kind === "company"
            ? "Every deal in Pandects that names this company, or a business it sold, as target or acquirer."
            : "Every deal in Pandects that lists this law firm as counsel to the target or the acquirer."}
        </span>
      }
    >
      {data ? (
        <ProfileBody profile={data} />
      ) : error ? (
        <ErrorState error={error} onRetry={() => void refetch()} />
      ) : (
        <div role="status" aria-label="Loading" className="space-y-6">
          <Skeleton className="h-28 w-full" />
          <Skeleton className="h-80 w-full" />
          <Skeleton className="h-96 w-full" />
        </div>
      )}
    </PageShell>
  );
}

function Figure({ label, value, note }: { label: string; value: ReactNode; note: ReactNode }) {
  return (
    <div className="min-w-0 py-3 sm:py-5">
      <dt className="text-sm font-medium">{label}</dt>
      <dd className="intel-figure-value">{value}</dd>
      <dd className="text-xs text-muted-foreground">{note}</dd>
    </div>
  );
}

function ProfileBody({ profile }: { profile: EntityProfile }) {
  const firm = profile.kind === "firm";
  const labels = ROLE_LABELS[profile.kind];
  const { value } = profile;
  const first = profile.years.at(0)?.year;
  const last = profile.years.at(-1)?.year;
  const reported = `${formatCount(value.reported_count)} of ${formatCount(profile.deal_count)} deals`;
  // A counterparty seen once says nothing about who a company deals with.
  const repeatParties = firm ? profile.parties : profile.parties.filter((row) => row.deal_count > 1);

  return (
    <div className="intel-stack">
      <dl className="intel-figures surface-mist panel-gutter">
        <Figure
          label="Deals"
          value={<span className="text-vermilion">{formatCount(profile.deal_count)}</span>}
          note={first === last ? `Filed ${first}` : `Filed ${first} to ${last}`}
        />
        <Figure
          label={labels.target}
          value={formatCount(profile.target_count)}
          note={firm ? "Advised the company being acquired" : "This company, or a business it sold, was being acquired"}
        />
        <Figure
          label={labels.acquirer}
          value={formatCount(profile.acquirer_count)}
          note={firm ? "Advised the buyer" : "This company was buying"}
        />
        <Figure
          label="Reported value"
          value={formatCompactCurrencyValue(value.total)}
          note={value.reported_count ? `Total across the ${reported} with a value` : "No deal states a value"}
        />
        <Figure
          label="Median deal"
          value={formatCompactCurrencyValue(value.median)}
          note={value.reported_count ? `Middle value of those ${formatCount(value.reported_count)}` : "No deal states a value"}
        />
      </dl>

      <EntityYears profile={profile} />

      <div className="intel-rankings">
        {firm ? (
          <>
            <EntityRanking title="Clients" kind="company" rows={profile.parties} total={profile.party_count} />
            <EntityRanking
              title="Firms across the table"
              kind="firm"
              rows={profile.opposing_counsel}
              total={profile.opposing_counsel_count}
            />
          </>
        ) : (
          <>
            <EntityRanking title="Its law firms" kind="firm" rows={profile.counsel} total={profile.counsel_count} />
            <EntityRanking
              title="Law firms across the table"
              kind="firm"
              rows={profile.opposing_counsel}
              total={profile.opposing_counsel_count}
            />
            <EntityRanking
              title="Repeat counterparties"
              kind="company"
              rows={repeatParties}
              total={repeatParties.length}
            />
          </>
        )}
      </div>

      <EntityDeals profile={profile} />

      <p className="prose-copy text-sm text-muted-foreground">
        {firm ? (
          <>
            Renames and offices of a firm count as one firm, and firms that later merged stay separate.
            Counsel is listed only where an agreement or its filing names it.
          </>
        ) : (
          <>
            Counted from deals that print this name: {sentence(profile.printed_names.join("; "))} Parents,
            subsidiaries, and merger vehicles under other names are not included.
          </>
        )}{" "}
        See <Link to="/sources-methods" className="underline underline-offset-4">sources and methods</Link>.
      </p>
    </div>
  );
}
