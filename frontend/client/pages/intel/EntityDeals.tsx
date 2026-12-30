import { useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { ArrowDown, ArrowRight, ArrowUp } from "lucide-react";
import type { EntityDeal, EntityProfile } from "@shared/entities";
import { CounselNames, EntityName } from "@/components/entity/EntityName";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { useIsMobile } from "@/hooks/use-mobile";
import { buildAgreementHref } from "@/lib/agreement-links";
import { formatCompactCurrencyValue, formatCount, formatEnumValue } from "@/lib/format-utils";
import type { Role } from "./labels";

const PAGE_SIZE = 25;

type Filter = "all" | Role;
type Sort = { by: "filed" | "value"; ascending: boolean };

/** Deals with no reported value sort last in both directions. */
export function sortDeals(deals: EntityDeal[], sort: Sort): EntityDeal[] {
  const direction = sort.ascending ? 1 : -1;
  return [...deals].sort((a, b) => {
    if (sort.by === "value") {
      if (a.value === null || b.value === null) return Number(a.value === null) - Number(b.value === null);
      return direction * (a.value - b.value);
    }
    return direction * (a.filing_date ?? "").localeCompare(b.filing_date ?? "");
  });
}

const ROLE_SHORT: Record<Role, string> = { target: "Target", acquirer: "Acquirer" };

/** The law firms a row names: the company's own, or the ones across from the firm. */
function rowCounsel(profile: EntityProfile, deal: EntityDeal): string[] {
  const sides: Role[] = profile.kind === "company"
    ? deal.roles
    : deal.roles.map((role) => (role === "target" ? "acquirer" : "target"));
  return [...new Set(sides.flatMap((side) => deal[`${side}_counsel`]))]
    .filter((name) => profile.kind === "company" || name !== profile.name);
}

/** A deal that did not close says so beside its value. */
function Status({ status }: { status: string | null }) {
  if (!status || status === "complete") return null;
  return <span className="block text-xs text-muted-foreground">{formatEnumValue(status)}</span>;
}

export function EntityDeals({ profile }: { profile: EntityProfile }) {
  const [filter, setFilter] = useState<Filter>("all");
  const [sort, setSort] = useState<Sort>({ by: "filed", ascending: false });
  const [shown, setShown] = useState(PAGE_SIZE);
  const onPhone = useIsMobile();
  const location = useLocation();
  const bothRoles = profile.target_count > 0 && profile.acquirer_count > 0;
  const deals = sortDeals(
    filter === "all" ? profile.deals : profile.deals.filter((deal) => deal.roles.includes(filter)),
    sort,
  );
  const visible = deals.slice(0, shown);
  const counselHeading = profile.kind === "company" ? "Its counsel" : "Other side’s counsel";
  const except = profile.slug;

  const name = (deal: EntityDeal, value: string) => (
    <EntityName
      kind="company"
      name={value}
      agreement={deal.agreement_uuid}
      except={profile.kind === "company" ? except : undefined}
    />
  );
  const value = (deal: EntityDeal) => deal.value === null
    ? <><span aria-hidden="true">—</span><span className="sr-only">Not reported</span></>
    : formatCompactCurrencyValue(deal.value);
  const open = (deal: EntityDeal) => (
    <Link
      to={buildAgreementHref({ agreementUuid: deal.agreement_uuid, from: location })}
      aria-label={`Open agreement: ${deal.target}, Acquirer: ${deal.acquirer}`}
      className="inline-flex size-9 items-center justify-center rounded-md text-primary hover:bg-accent focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
    >
      <ArrowRight className="size-4" aria-hidden="true" />
    </Link>
  );
  const roles = (deal: EntityDeal) => (
    <span className="flex flex-wrap gap-1">
      {deal.roles.map((role) => <Badge key={role} variant="metadata">{ROLE_SHORT[role]}</Badge>)}
    </span>
  );
  const sortHeader = (by: Sort["by"], label: string) => {
    const active = sort.by === by;
    const Arrow = sort.ascending ? ArrowUp : ArrowDown;
    return (
      <th
        scope="col"
        aria-sort={active ? (sort.ascending ? "ascending" : "descending") : undefined}
        className={by === "value" ? "intel-value" : "intel-year"}
      >
        <button
          type="button"
          onClick={() => setSort({ by, ascending: active ? !sort.ascending : false })}
          className="inline-flex items-center gap-1 rounded-sm font-medium hover:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
        >
          {label}
          {active ? <Arrow className="size-3.5" aria-hidden="true" /> : null}
        </button>
      </th>
    );
  };

  return (
    <section className="chart-panel" aria-labelledby="entity-deals">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 id="entity-deals" className="text-xl font-[580] leading-tight tracking-[-0.035em]">Deals</h2>
        {bothRoles ? (
          <SegmentedControl<Filter>
            aria-label="Filter deals by role"
            value={filter}
            onValueChange={(next) => { setFilter(next); setShown(PAGE_SIZE); }}
            options={[
              { value: "all", label: `All ${formatCount(profile.deal_count)}` },
              { value: "target", label: `Target ${formatCount(profile.target_count)}` },
              { value: "acquirer", label: `Acquirer ${formatCount(profile.acquirer_count)}` },
            ]}
          />
        ) : null}
      </div>

      {onPhone ? (
        <ul className="mt-3 divide-y divide-border border-t">
          {visible.map((deal) => (
            <li key={deal.agreement_uuid} className="grid grid-cols-[minmax(0,1fr)_auto] gap-x-2 py-3 text-sm">
              <div className="min-w-0 wrap-anywhere">
                <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-muted-foreground">
                  <span className="tabular-nums">{deal.year ?? "—"}</span>
                  <span className="font-medium tabular-nums text-foreground">{value(deal)}</span>
                  {roles(deal)}
                  {deal.deal_status && deal.deal_status !== "complete"
                    ? <span className="text-xs">{formatEnumValue(deal.deal_status)}</span>
                    : null}
                </div>
                <p className="mt-1.5 font-medium">{name(deal, deal.target)}</p>
                <p><span aria-hidden="true">← </span><span className="sr-only">Acquirer: </span>{name(deal, deal.acquirer)}</p>
                {rowCounsel(profile, deal).length ? (
                  <p className="mt-1.5 text-muted-foreground">
                    {counselHeading}: <CounselNames names={rowCounsel(profile, deal)} />
                  </p>
                ) : null}
              </div>
              <div>{open(deal)}</div>
            </li>
          ))}
        </ul>
      ) : (
        <table className="intel-table mt-3 text-sm">
          <thead className="border-b text-muted-foreground">
            <tr>
              {sortHeader("filed", "Filed")}
              <th scope="col">Target</th>
              <th scope="col">Acquirer</th>
              {sortHeader("value", "Value")}
              <th scope="col" className="intel-role">{profile.kind === "company" ? "Role" : "Advised"}</th>
              <th scope="col" className="intel-counsel">{counselHeading}</th>
              <th scope="col" className="intel-open"><span className="sr-only">Open</span></th>
            </tr>
          </thead>
          <tbody className="divide-y divide-border">
            {visible.map((deal) => (
              <tr key={deal.agreement_uuid} className="hover:bg-accent/40">
                <td className="tabular-nums text-muted-foreground">{deal.year ?? "—"}</td>
                <td className="font-medium">{name(deal, deal.target)}</td>
                <td>{name(deal, deal.acquirer)}</td>
                <td className="intel-value tabular-nums">
                  {value(deal)}
                  <Status status={deal.deal_status} />
                </td>
                <td>{roles(deal)}</td>
                <td className="intel-counsel text-muted-foreground">
                  {rowCounsel(profile, deal).length
                    ? <CounselNames names={rowCounsel(profile, deal)} />
                    : "—"}
                </td>
                <td className="intel-open">{open(deal)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {deals.length > visible.length ? (
        <div className="mt-3 flex flex-wrap items-center gap-3 text-sm text-muted-foreground">
          <Button type="button" variant="outline" size="sm" onClick={() => setShown(shown + PAGE_SIZE * 2)}>
            Show more
          </Button>
          <span role="status">{formatCount(visible.length)} of {formatCount(deals.length)} deals shown</span>
        </div>
      ) : null}
    </section>
  );
}
