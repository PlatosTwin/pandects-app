import { useState } from "react";
import { Link } from "react-router-dom";

import { ExcerptActions } from "@/components/favorites/ExcerptActions";
import { ErrorState } from "@/components/StateMessage";
import { contextString, favoriteHeading, favoriteHref } from "@/components/favorites/helpers";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useAuth } from "@/hooks/use-auth";
import { useSavedExcerpts } from "@/hooks/use-saved-excerpts";
import type { Favorite } from "@/lib/favorites-api";
import { formatDateValue } from "@/lib/format-utils";
import { AccountShell } from "./account/AccountShell";

export default function SavedExcerpts() {
  const { status, user } = useAuth();
  return (
    <AccountShell title="Saved excerpts">
      {status === "authenticated" && user ? (
        <ExcerptList key={user.id} userId={user.id} />
      ) : null}
    </AccountShell>
  );
}

function ExcerptList({ userId }: { userId: string }) {
  const [search, setSearch] = useState("");
  const excerpts = useSavedExcerpts(userId);

  if (excerpts.isPending) {
    return <p role="status" className="text-sm text-muted-foreground">Loading excerpts…</p>;
  }
  if (excerpts.isError) {
    return (
      <ErrorState variant="inline" error={excerpts.error} onRetry={() => void excerpts.refetch()} />
    );
  }
  if (!excerpts.data.length) {
    return (
      <p className="text-sm leading-relaxed text-muted-foreground">
        To save your first excerpt,{" "}
        <Link to="/search" className="text-primary underline underline-offset-4">find an agreement</Link>,
        select text in the reader, and choose <strong>Save</strong>.
      </p>
    );
  }

  const term = search.trim().toLowerCase();
  const visible = term
    ? excerpts.data.filter((fav) => [
        favoriteHeading(fav, null),
        contextString(fav, "section_title"),
        contextString(fav, "quote"),
        fav.note,
      ].some((text) => text?.toLowerCase().includes(term)))
    : excerpts.data;

  return (
    <div className="min-w-0">
      <div className="flex flex-wrap items-center justify-between gap-3 pb-4">
        <Input
          type="search"
          aria-label="Search saved excerpts"
          placeholder="Search parties, excerpts, and notes"
          autoComplete="off"
          className="max-w-sm"
          value={search}
          onChange={(event) => setSearch(event.target.value)}
        />
        <span role="status" className="text-sm tabular-nums text-muted-foreground">
          {term ? `${visible.length} of ${excerpts.data.length}` : visible.length}{" "}
          {excerpts.data.length === 1 ? "excerpt" : "excerpts"}
        </span>
      </div>
      {visible.length ? (
        <ol className="divide-y divide-border border-t border-border">
          {visible.map((fav) => (
            <Excerpt key={fav.id} fav={fav} userId={userId} />
          ))}
        </ol>
      ) : (
        <Button variant="link" className="px-0" onClick={() => setSearch("")}>Clear search</Button>
      )}
    </div>
  );
}

function Excerpt({ fav, userId }: { fav: Favorite; userId: string }) {
  const source = favoriteHeading(fav, null);
  const section = contextString(fav, "section_title");
  const href = favoriteHref(fav, "/account/excerpts");
  const quote = contextString(fav, "quote") ?? "";
  return (
    <li className="min-w-0 space-y-3 py-6 wrap-anywhere">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="min-w-0 text-base font-semibold">
          {href ? (
            <Link to={href} state={{ readerExcerpt: fav.id }} className="block text-primary underline-offset-4 hover:underline">
              {source}{" "}
              {section && (
                <span className="mt-1 block text-sm font-normal text-muted-foreground">{section}</span>
              )}
            </Link>
          ) : source}
        </h2>
        {fav.created_at && (
          <time dateTime={fav.created_at} className="text-xs text-muted-foreground">
            {formatDateValue(fav.created_at)}
          </time>
        )}
      </div>
      <blockquote className="border-l border-primary/35 pl-4 leading-relaxed whitespace-pre-wrap">
        {href ? (
          <Link to={href} state={{ readerExcerpt: fav.id }} className="block hover:text-primary" title="Go to saved passage">
            {quote}
          </Link>
        ) : quote}
      </blockquote>
      <ExcerptActions fav={fav} userId={userId} source={source} quote={quote} />
    </li>
  );
}
