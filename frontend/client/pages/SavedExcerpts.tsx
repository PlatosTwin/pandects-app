import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";

import { ErrorState } from "@/components/StateMessage";
import { ConfirmDeleteDialog } from "@/components/favorites/ConfirmDeleteDialog";
import { contextString, favoriteHeading, favoriteHref } from "@/components/favorites/helpers";
import { Button } from "@/components/ui/button";
import { CopyButton } from "@/components/ui/copy-button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { useFavorites } from "@/contexts/FavoritesContext";
import { useAuth } from "@/hooks/use-auth";
import { listFavorites, patchFavorite, type Favorite } from "@/lib/favorites-api";
import { formatDateValue } from "@/lib/format-utils";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";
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
  const excerpts = useQuery({
    queryKey: keys.favorites.excerpts(userId),
    queryFn: () => listFavorites("excerpt"),
    enabled: !IS_SERVER_RENDER,
    staleTime: 0,
    gcTime: 0,
    retry: false,
    refetchOnWindowFocus: false,
  });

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
  const client = useQueryClient();
  const { deleteFavorite } = useFavorites();
  const [draft, setDraft] = useState<string | null>(null);
  const [confirming, setConfirming] = useState(false);
  const source = favoriteHeading(fav, null);
  const section = contextString(fav, "section_title");
  const href = favoriteHref(fav, "/account/excerpts");
  const quote = contextString(fav, "quote") ?? "";
  const change = useMutation({
    gcTime: 0,
    mutationFn: async (action: "save" | "remove") => {
      if (action === "remove") {
        await deleteFavorite("excerpt", fav.item_uuid, fav.id);
        return null;
      }
      return (await patchFavorite(fav.id, { note: draft?.trim() || null })).favorite;
    },
    onSuccess: (updated) => {
      // Both the full Favorites list and this account's excerpts share this prefix.
      client.setQueriesData<Favorite[]>({ queryKey: keys.favorites.list(userId) }, (items) =>
        updated
          ? items?.map((item) => item.id === fav.id ? updated : item)
          : items?.filter((item) => item.id !== fav.id),
      );
      setDraft(null);
      setConfirming(false);
    },
  });

  return (
    <li className="min-w-0 space-y-3 py-6 wrap-anywhere">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="min-w-0 text-base font-semibold">
          {href ? (
            <Link to={href} className="block text-primary underline-offset-4 hover:underline">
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
        {quote}
      </blockquote>
      {draft !== null ? (
        <form
          className="space-y-2"
          onSubmit={(event) => {
            event.preventDefault();
            change.mutate("save");
          }}
        >
          <Textarea
            autoFocus
            aria-label={`Note for ${source}`}
            value={draft}
            disabled={change.isPending}
            onChange={(event) => setDraft(event.target.value)}
          />
          {change.isError && (
            <p role="alert" className="text-sm text-destructive">Couldn’t save the note. Try again.</p>
          )}
          <div className="flex gap-2">
            <Button size="sm" disabled={change.isPending}>{change.isPending ? "Saving…" : "Save note"}</Button>
            <Button type="button" variant="ghost" size="sm" disabled={change.isPending} onClick={() => setDraft(null)}>
              Cancel
            </Button>
          </div>
        </form>
      ) : (
        <>
          {fav.note && (
            <p className="text-sm leading-relaxed whitespace-pre-wrap text-muted-foreground">
              <span className="sr-only">Note. </span>{fav.note}
            </p>
          )}
          <div className="-ml-2 flex flex-wrap items-center gap-x-1 text-muted-foreground">
            <Button
              size="sm"
              variant="ghost"
              className="px-2"
              onClick={() => {
                change.reset();
                setDraft(fav.note ?? "");
              }}
            >
              {fav.note ? "Edit note" : "Add note"}
            </Button>
            <CopyButton value={quote} showLabel label="Copy text" idleText="Copy text" className="h-9 px-2" />
            <Button
              size="sm"
              variant="ghost"
              className="px-2 hover:text-destructive"
              onClick={() => {
                change.reset();
                setConfirming(true);
              }}
            >
              Remove
            </Button>
          </div>
        </>
      )}
      {confirming && (
        <ConfirmDeleteDialog
          open
          onOpenChange={(open) => {
            if (!change.isPending) setConfirming(open);
          }}
          title="Remove this excerpt?"
          description={
            <>
              This also removes the excerpt and its note from Favorites.
              {change.isError && (
                <span role="alert" className="mt-2 block text-destructive">
                  Couldn’t remove this excerpt. Try again.
                </span>
              )}
            </>
          }
          confirmLabel={change.isPending ? "Removing…" : "Remove excerpt"}
          pending={change.isPending}
          onConfirm={() => change.mutate("remove")}
        />
      )}
    </li>
  );
}
