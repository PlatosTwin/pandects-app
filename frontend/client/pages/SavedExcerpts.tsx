import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ArrowRight, Search } from "lucide-react";
import { useMemo, useState } from "react";
import { EntityName } from "@/components/entity/EntityName";
import { Link } from "react-router-dom";

import { ErrorState } from "@/components/StateMessage";
import { ExcerptActions } from "@/components/favorites/ExcerptActions";
import { batchStaleTime, fetchAgreementMetadataBatch, fetchSectionDetailsBatch } from "@/components/favorites/api";
import { contextString, favoriteHref } from "@/components/favorites/helpers";
import { useSavedReturn } from "@/components/favorites/use-saved-return";
import { useFavorites } from "@/contexts/FavoritesContext";
import { NestedCheckboxFilter } from "@/components/search/NestedCheckboxFilter";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { useAuth } from "@/hooks/use-auth";
import { useSavedExcerpts } from "@/hooks/use-saved-excerpts";
import type { Favorite } from "@/lib/favorites-api";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";
import { splitSearchHeading } from "@/lib/section-heading";
import { AccountShell } from "./account/AccountShell";
import { groupExcerpts, indexExcerpts, type ExcerptRow, type GroupBy } from "./account/excerpt-index";

const GROUPS = [
  { value: "agreement", label: "By agreement" },
  { value: "date", label: "By date" },
  { value: "clause", label: "By clause type" },
] as const;

const HEADER = "mb-4 flex-row flex-wrap items-baseline justify-between gap-1 sm:mb-5 sm:items-baseline";

export default function SavedExcerpts() {
  const { status, user } = useAuth();
  if (status !== "authenticated" || !user) return <AccountShell title="Saved excerpts" className={HEADER}>{null}</AccountShell>;
  return <ExcerptList key={user.id} userId={user.id} />;
}

function ExcerptList({ userId }: { userId: string }) {
  const excerpts = useSavedExcerpts(userId);
  if (excerpts.data?.length) return <Collection favorites={excerpts.data} userId={userId} />;
  return (
    <AccountShell title="Saved excerpts" className={HEADER}>
      {excerpts.isPending ? (
        <p role="status" className="text-sm text-muted-foreground">Loading excerpts…</p>
      ) : excerpts.isError ? (
        <ErrorState variant="inline" error={excerpts.error} onRetry={() => void excerpts.refetch()} />
      ) : (
        <p className="text-sm leading-relaxed text-muted-foreground">
          To save your first excerpt,{" "}
          <Link to="/search" className="text-primary underline underline-offset-4">find an agreement</Link>,
          select text in the reader, and choose <strong>Save</strong>.
        </p>
      )}
    </AccountShell>
  );
}

function useExcerptIndex(favorites: Favorite[]) {
  const { agreementIds, sectionIds } = useMemo(() => {
    const agreements = new Set<string>();
    const sections = new Set<string>();
    for (const fav of favorites) {
      if (fav.agreement_uuid) agreements.add(fav.agreement_uuid);
      const id = contextString(fav, "section_uuid");
      if (id) sections.add(id);
    }
    return { agreementIds: [...agreements].sort(), sectionIds: [...sections].sort() };
  }, [favorites]);
  const agreements = useQuery({
    queryKey: keys.favorites.agreementMetadata(agreementIds),
    queryFn: () => fetchAgreementMetadataBatch(agreementIds),
    enabled: !IS_SERVER_RENDER && agreementIds.length > 0,
    placeholderData: keepPreviousData,
    staleTime: batchStaleTime(agreementIds),
  });
  const sections = useQuery({
    queryKey: keys.favorites.sectionDetails(sectionIds),
    queryFn: () => fetchSectionDetailsBatch(sectionIds),
    enabled: !IS_SERVER_RENDER && sectionIds.length > 0,
    placeholderData: keepPreviousData,
    staleTime: batchStaleTime(sectionIds),
  });
  const loading = sectionIds.length > 0 && (sections.isPending || sections.isPlaceholderData);
  const index = useMemo(() => indexExcerpts(favorites, agreements.data ?? {}, sections.data ?? {}, loading),
    [favorites, agreements.data, sections.data, loading]);
  return { index, loading, ready: !loading && !agreements.isLoading };
}

function Collection({ favorites, userId }: { favorites: Favorite[]; userId: string }) {
  const { index, loading, ready } = useExcerptIndex(favorites);
  const { savedReturns } = useFavorites();
  const { initial, remember, container } = useSavedReturn(savedReturns.excerpts, ready);
  const [search, setSearch] = useState(initial?.search ?? "");
  const [groupBy, setGroupBy] = useState<GroupBy>(initial?.groupBy ?? "agreement");
  const [selected, setSelected] = useState<string[]>(initial?.selected ?? []);
  const active = selected.filter((id) => Object.hasOwn(index.labels, id));
  const { count, repeated, groups } = groupExcerpts(index, groupBy, active, search);

  return (
    <AccountShell
      title="Saved excerpts"
      className={HEADER}
      actions={
        <span role="status" className="text-sm tabular-nums text-muted-foreground">
          {count < favorites.length ? `${count} of ${favorites.length}` : count} saved
        </span>
      }
    >
      <div className="@container min-w-0">
        <div className="grid items-center gap-2 pb-3 @min-[30rem]:grid-cols-[minmax(0,1fr)_auto] @min-[43rem]:grid-cols-[minmax(0,1fr)_minmax(10rem,13rem)_auto]">
          <div className="relative min-w-0 @min-[30rem]:col-span-2 @min-[43rem]:col-span-1">
            <Search aria-hidden="true" className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground" />
            <Input
              type="search"
              aria-label="Search saved excerpts"
              placeholder="Search excerpts and notes"
              autoComplete="off"
              className="pl-9"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
            />
          </div>
          <NestedCheckboxFilter
            className="min-w-0"
            label="Filter by clause type"
            noun="clause types"
            placeholder="Filter by clause type"
            data={index.tree}
            selectedValues={active}
            labelById={index.labels}
            onToggle={(id) => setSelected((ids) =>
              ids.includes(id) ? ids.filter((value) => value !== id) : [...ids, id])}
            onClear={() => setSelected([])}
            isLoading={loading}
            disabled={loading}
          />
          <SegmentedControl<GroupBy>
            value={groupBy}
            onValueChange={setGroupBy}
            options={loading ? GROUPS.map((item) => ({ ...item, disabled: item.value === "clause" })) : GROUPS}
            aria-label="Group excerpts by"
            size="sm"
            className="justify-between [&>button]:h-9 [&>button]:grow [&>button]:px-1.5 @min-[30rem]:[&>button]:px-2.5"
          />
        </div>
        {repeated && (
          <p className="pb-2 text-xs text-muted-foreground">
            Excerpts with multiple clause types appear in each matching group.
          </p>
        )}
        {groups.length ? (
          <div ref={container} onClickCapture={event => remember(event, { search, groupBy, selected })}
            className="divide-y divide-border border-y border-border">
            {groups.map(([key, rows]) => (
              <section key={key} className="min-w-0 py-3.5 wrap-anywhere">
                <h2 className="text-sm font-medium tracking-normal">
                  {groupBy === "agreement" ? <Parties row={rows[0]} /> :
                    groupBy === "date" ? key : index.labels[key]}
                </h2>
                <ol className="mt-1.5 space-y-3">
                  {rows.map((row) => (
                    <Excerpt key={row.fav.id} row={row} groupBy={groupBy} group={key} userId={userId} />
                  ))}
                </ol>
              </section>
            ))}
          </div>
        ) : (
          <p className="border-t py-4 text-sm text-muted-foreground">
            No matching excerpts.{" "}
            <Button
              variant="link"
              className="px-1"
              onClick={() => { setSearch(""); setSelected([]); }}
            >
              {active.length ? "Clear filters" : "Clear search"}
            </Button>
          </p>
        )}
      </div>
    </AccountShell>
  );
}

function Parties({ row }: { row: ExcerptRow }) {
  return (
    <span className="flex items-baseline gap-2 text-sm font-normal text-muted-foreground">
      <span className="shrink-0 tabular-nums empty:hidden sm:w-16 sm:empty:block">{row.year}</span>
      <span>
        <strong className="font-medium text-foreground">
          {row.target || row.acquirer
            ? <EntityName kind="company" name={row.target || row.acquirer || ""} agreement={row.fav.agreement_uuid ?? undefined} />
            : row.source}
        </strong>
        {row.target && row.acquirer && <> ← <EntityName kind="company" name={row.acquirer} agreement={row.fav.agreement_uuid ?? undefined} /></>}
      </span>
    </span>
  );
}

function Excerpt({ row, groupBy, group, userId }: { row: ExcerptRow; groupBy: GroupBy; group: string; userId: string }) {
  const { fav, title, source, quote, date, unavailable } = row;
  const heading = splitSearchHeading(title);
  const href = unavailable ? null : favoriteHref(fav, "/account/excerpts");
  const state = { readerExcerpt: fav.id };
  return (
    <li className="min-w-0" data-saved-row={`${fav.id}:${group}`}>
      {groupBy !== "agreement" && <Parties row={row} />}
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="min-w-0 text-base leading-snug font-semibold">
          {href ? (
            <Link
              to={href}
              state={state}
              aria-label={[source, heading.number, heading.title].filter(Boolean).join(" ")}
              className="flex items-baseline gap-2 underline-offset-4 hover:text-primary hover:underline"
            >
              <span className="shrink-0 text-sm font-medium tracking-normal text-muted-foreground tabular-nums empty:hidden sm:w-16 sm:empty:block">
                {heading.number}
              </span>
              {heading.title}
            </Link>
          ) : title}
        </h3>
        {groupBy !== "date" && fav.created_at && (
          <time dateTime={fav.created_at} className="shrink-0 text-xs tabular-nums text-muted-foreground">{date}</time>
        )}
      </div>
      <div className="mt-1 space-y-1.5 sm:pl-18">
        <blockquote className="leading-relaxed whitespace-pre-wrap">
          {href ? (
            <Link to={href} state={state} className="block hover:text-primary" title="Go to saved passage">
              {quote}
            </Link>
          ) : quote}
        </blockquote>
        <ExcerptActions
          fav={fav}
          userId={userId}
          source={source}
          quote={quote}
          openAction={href ? (
            <Button asChild variant="link" size="sm" className="gap-1 px-2 max-sm:h-10">
              <Link to={href} state={state}>Open passage <ArrowRight aria-hidden="true" /></Link>
            </Button>
          ) : unavailable && (
            <span className="px-2 text-sm text-muted-foreground">This agreement is no longer available.</span>
          )}
        />
      </div>
    </li>
  );
}
