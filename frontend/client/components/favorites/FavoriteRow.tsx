import { CSS } from "@dnd-kit/utilities";
import { useDraggable } from "@dnd-kit/core";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useCallback, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, GripVertical, Trash2 } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { FocusableButton } from "@/components/ui/focusable-button";
import { Checkbox } from "@/components/ui/checkbox";
import { NoteSaveError } from "@/components/favorites/NoteSaveError";
import { NoteTextarea } from "@/components/favorites/NoteTextarea";
import { useNoteDraft } from "@/components/favorites/use-note-draft";
import { TagEditor } from "@/components/favorites/TagEditor";
import { ConfirmFavoriteRemoval } from "./ConfirmDeleteDialog";
import { refreshSavedIfGone } from "./refresh-saved";
import { updateFavoriteInLists } from "./update-favorite-in-lists";
import { TagPill } from "@/components/favorites/TagPill";
import { useTaxonomy } from "@/hooks/use-taxonomy";
import { useToast } from "@/hooks/use-toast";
import { errorMessage } from "@/lib/api/client";
import { useFavorites } from "@/contexts/FavoritesContext";
import { indexClauseTypeLabels } from "@/lib/clause-type-index";
import { returnFocusTo } from "@/lib/restore-focus";
import { cn } from "@/lib/utils";
import {
  bulkUpdateFavoriteTags,
  type Favorite,
  type FavoriteTag,
} from "@/lib/favorites-api";
import {
  formatCompactCurrencyValue,
  formatDateValue,
} from "@/lib/format-utils";

import {
  contextLabels,
  contextString,
  favoriteHeading,
  favoriteHref,
  firstWords,
  stripXmlText,
  besideSavedRow,
} from "./helpers";
import {
  TYPE_LABELS,
  type AgreementMetadata,
  type SectionDetails,
} from "./types";

/** A section can carry about 25 types; the rest are counted, with their names in the tooltip. */
const MAX_TYPE_BADGES = 6;

type TagEdit = { tag: FavoriteTag; selected: boolean };

function TaxClausePreview({ fav }: { fav: Favorite }) {
  const anchor = contextString(fav, "anchor_label");
  const label = [
    contextString(fav, "clause_type_label"),
    contextString(fav, "section_title"),
    anchor && `Clause ${anchor}`,
  ].filter(Boolean).join(" · ");
  const text = contextString(fav, "clause_text");
  if (!label && !text) return null;
  return (
    <div className="space-y-2 wrap-anywhere py-1 text-sm">
      {label && <p>{label}</p>}
      {text && <p className="line-clamp-2 leading-relaxed text-muted-foreground">{text}</p>}
    </div>
  );
}

export function FavoriteRow({
  userId,
  fav,
  agreement,
  sectionDetails,
  selected,
  onSelectChange,
  onTagsChanged,
  onTagDeleted,
}: {
  userId: string;
  fav: Favorite;
  /** undefined = not known (yet), null = no longer available. */
  agreement: AgreementMetadata | null | undefined;
  /** undefined = fetch pending, null = fetch failed. */
  sectionDetails: SectionDetails | null | undefined;
  selected: boolean;
  onSelectChange: (id: string, selected: boolean) => void;
  onTagsChanged: (id: string, tags: FavoriteTag[]) => void;
  onTagDeleted: (tagId: string) => void;
}) {
  const { toast } = useToast();
  const client = useQueryClient();
  const { deleteFavorite } = useFavorites();
  const note = useNoteDraft(userId, fav);
  const [confirming, setConfirming] = useState(false);
  const beside = useRef<HTMLElement>(null);
  const [rowBusy, setRowBusy] = useState(false);
  const [pendingTags, setPendingTags] = useState<TagEdit[]>([]);
  const busy = rowBusy || note.saving || pendingTags.length > 0;

  const href = agreement === null ? null : favoriteHref(fav);
  const excerptState = fav.item_type === "excerpt" ? { readerExcerpt: fav.id } : undefined;
  const heading = favoriteHeading(fav, agreement);

  const handleRemove = useCallback(async () => {
    beside.current = besideSavedRow(fav.id);
    setRowBusy(true);
    try {
      await deleteFavorite(fav.item_type, fav.item_uuid, fav.id);
      updateFavoriteInLists(client, userId, fav, null);
    } catch (error) {
      toast({ title: "Couldn't remove favorite", description: errorMessage(error, "Please try again."), variant: "destructive" });
    } finally {
      setRowBusy(false);
    }
  }, [client, userId, deleteFavorite, fav, toast]);

  // Apply individual edits in click order. Replacing the whole list from
  // fav.tags would lose earlier changes while their requests are pending.
  const editTags = useMutation({
    gcTime: 0,
    networkMode: "always",
    scope: { id: `favorite-tags:${fav.id}` },
    mutationFn: ({ tag, selected }: TagEdit) =>
      bulkUpdateFavoriteTags([fav.id], [tag.id], selected ? "add" : "remove"),
    onSuccess: ({ tags_by_favorite }) => {
      const tags = tags_by_favorite[fav.id];
      updateFavoriteInLists(client, userId, fav, { tags });
      onTagsChanged(fav.id, tags);
    },
    onError: (error) => {
      refreshSavedIfGone(client, error);
      toast({ title: "Couldn't update tags", variant: "destructive" });
    },
    onSettled: (_data, _error, edit) => {
      setPendingTags((pending) => pending.filter((entry) => entry !== edit));
    },
  });
  const handleChangeTag = (tag: FavoriteTag, selected: boolean) => {
    const edit = { tag, selected };
    setPendingTags((pending) => [...pending, edit]);
    editTags.mutate(edit);
  };
  const visibleTags = new Map(fav.tags.map((tag) => [tag.id, tag]));
  for (const { tag, selected } of pendingTags) {
    if (selected) visibleTags.set(tag.id, tag);
    else visibleTags.delete(tag.id);
  }

  const filingYear = agreement?.year ?? null;
  const dealValue = agreement?.transaction_price_total ?? null;
  const sectionArticleTitle =
    sectionDetails?.article_title ?? contextString(fav, "article_title");
  const sectionTitle =
    sectionDetails?.section_title ?? contextString(fav, "section_title");
  const sectionStandardIds =
    sectionDetails?.section_standard_id ??
    (Array.isArray(fav.context?.standard_id)
      ? fav.context.standard_id.filter(
          (value): value is string => typeof value === "string",
        )
      : []);
  // Server labels from the details batch; favorites starred from search also
  // saved labels in their context, which covers rows whose details are
  // loading or unavailable. Older favorites saved no labels, so only when an
  // id is still unlabeled does the row fall back to the (cached) taxonomy tree.
  const sectionTypeLabels =
    sectionDetails?.standard_id_labels ??
    contextLabels(fav, "standard_id_labels");
  const needsTreeLabels = sectionStandardIds.some(
    (id) => !sectionTypeLabels[id],
  );
  const { taxonomyTree } = useTaxonomy({ enabled: needsTreeLabels });
  const treeLabels = useMemo(
    () => (taxonomyTree ? indexClauseTypeLabels(taxonomyTree) : {}),
    [taxonomyTree],
  );
  const labeledSectionTypes = sectionStandardIds.flatMap((id) => {
    const label = sectionTypeLabels[id] ?? treeLabels[id];
    return label ? [{ id, label }] : [];
  });
  const sectionSnippet = firstWords(
    stripXmlText(sectionDetails?.xml ?? contextString(fav, "xml")),
    25,
  );
  const { listeners, setNodeRef, transform, isDragging } =
    useDraggable({
      id: fav.id,
      data: { favoriteId: fav.id, projectId: fav.project_id },
    });
  // Removing a tag can take the row out of the current filter.
  const toNextRow = useMemo(() => returnFocusTo(() => besideSavedRow(fav.id)), [fav.id]);
  const style = {
    transform: CSS.Translate.toString(transform),
  };

  return (
    <div
      ref={setNodeRef}
      data-saved-row={fav.id}
      style={style}
      className={cn(
        "relative transition-colors [contain-intrinsic-size:auto_10rem] [content-visibility:auto]",
        selected ? "bg-primary/5 shadow-[inset_3px_0_0_0_hsl(var(--primary))]" : "hover:bg-muted/50",
        isDragging && "z-10 bg-card opacity-90 shadow-overlay ring-2 ring-primary",
      )}
    >
      <div ref={toNextRow} className="relative p-4">
        <div className="min-w-0 space-y-2">
          <div className="flex flex-wrap items-center gap-1.5 tabular-nums sm:pr-36">
            {/* For a pointer only. "Move to project" does the same job from the keyboard. */}
            <span
              className="inline-flex h-10 w-10 cursor-grab select-none items-center justify-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground active:cursor-grabbing sm:h-6 sm:w-6"
              aria-hidden="true"
              title="Drag to project"
              {...listeners}
            >
              <GripVertical className="h-3.5 w-3.5" />
            </span>
            <Checkbox
              checked={selected}
              onCheckedChange={(checked) =>
                onSelectChange(fav.id, checked === true)
              }
              aria-label={`Select ${heading}`}
              className="mr-1"
            />
            <Badge
              variant="secondary"
              className="rounded-md px-1.5 py-0 text-[11px]"
            >
              {TYPE_LABELS[fav.item_type]}
            </Badge>
            <span className="text-xs text-muted-foreground">
              {fav.item_type === "excerpt" ? "Saved" : "Starred"} {formatDateValue(fav.created_at)}
            </span>
            {filingYear ? (
              <span className="text-xs text-muted-foreground">
                {filingYear}
              </span>
            ) : null}
            {dealValue ? (
              <span className="text-xs text-muted-foreground">
                {formatCompactCurrencyValue(dealValue)}
              </span>
            ) : null}
          </div>
          <h3 className="wrap-anywhere text-lg font-semibold leading-snug tracking-tight text-foreground sm:pr-36">
            {heading}
          </h3>
          {agreement === null ? (
            <p className="text-sm text-muted-foreground">
              This agreement is no longer available.
            </p>
          ) : null}

          {fav.item_type === "tax_clause" && <TaxClausePreview fav={fav} />}

          {fav.item_type === "excerpt" ? (
            <div className="space-y-2 wrap-anywhere py-1">
              {sectionTitle ? (
                <p className="text-sm leading-snug text-muted-foreground">{sectionTitle}</p>
              ) : null}
              <blockquote className="border-l-2 border-border pl-3 text-sm leading-relaxed whitespace-pre-wrap">
                {href ? (
                  <Link to={href} state={excerptState} className="block hover:text-primary" title="Go to saved passage">
                    {contextString(fav, "quote")}
                  </Link>
                ) : contextString(fav, "quote")}
              </blockquote>
            </div>
          ) : null}

          {fav.item_type === "section" ? (
            <div className="space-y-2 wrap-anywhere py-1">
              {labeledSectionTypes.length > 0 ? (
                <div className="flex flex-wrap gap-1.5">
                  {labeledSectionTypes.slice(0, MAX_TYPE_BADGES).map(({ id, label }) => (
                    <Badge
                      key={id}
                      variant="outline"
                      className="max-w-full rounded-md px-2 py-0.5 text-[11px] font-medium"
                      title={label}
                    >
                      <span className="truncate">{label}</span>
                    </Badge>
                  ))}
                  {labeledSectionTypes.length > MAX_TYPE_BADGES ? (
                    <span
                      className="self-center text-xs text-muted-foreground"
                      title={labeledSectionTypes
                        .slice(MAX_TYPE_BADGES)
                        .map(({ label }) => label)
                        .join("; ")}
                    >
                      +{labeledSectionTypes.length - MAX_TYPE_BADGES} more
                    </span>
                  ) : null}
                </div>
              ) : null}
              {(sectionArticleTitle || sectionTitle) && (
                <div className="text-sm leading-snug text-foreground">
                  {sectionArticleTitle ? (
                    <span className="font-medium">{sectionArticleTitle}</span>
                  ) : null}
                  {sectionArticleTitle && sectionTitle ? (
                    <span className="text-muted-foreground"> / </span>
                  ) : null}
                  {sectionTitle ? <span>{sectionTitle}</span> : null}
                </div>
              )}
              {sectionSnippet ? (
                <p className="line-clamp-2 text-sm leading-relaxed text-muted-foreground">
                  {sectionSnippet}
                </p>
              ) : sectionDetails === undefined ? (
                <p className="text-sm text-muted-foreground">
                  Section details are loading…
                </p>
              ) : (
                <p className="text-sm text-muted-foreground">
                  Details unavailable
                </p>
              )}
            </div>
          ) : null}

          <div className="flex flex-wrap items-center gap-1.5">
            <TagEditor
              selectedTagIds={[...visibleTags.keys()]}
              onTagChange={handleChangeTag}
              onTagDeleted={onTagDeleted}
              showSelectedTags={false}
              triggerLabel={visibleTags.size === 0 ? "Add tags" : "Edit tags"}
              itemName={heading}
            />
            {[...visibleTags.values()].map((t) => (
              <TagPill
                key={t.id}
                name={t.name}
                color={t.color}
                onRemove={() => handleChangeTag(t, false)}
              />
            ))}
          </div>

          {note.draft ? (
            <div className="space-y-2">
              <NoteTextarea
                autoFocus={note.autoFocus}
                aria-label={`Note for ${heading}`}
                value={note.draft.text}
                onChange={(e) => note.edit(e.target.value)}
                onSave={note.save}
                saving={busy}
                rows={3}
                placeholder="Add a note…"
              />
              <NoteSaveError draft={note.draft} />
              <div className="flex gap-2">
                <FocusableButton
                  size="sm"
                  onClick={note.save}
                  inactive={busy || note.draft.status === "removed"}
                >
                  {busy ? "Saving…" : "Save"}
                </FocusableButton>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={note.cancel}
                  disabled={busy}
                >
                  Cancel
                </Button>
              </div>
            </div>
          ) : fav.note ? (
            // The button covers the note, so its name cannot replace the text.
            <div className="relative min-h-11 w-fit max-w-full text-sm text-muted-foreground hover:text-foreground sm:min-h-0">
              <p className="whitespace-pre-wrap wrap-break-word">
                <span className="sr-only">Note. </span>
                {fav.note}
              </p>
              <button
                type="button"
                id={note.openerId}
                onClick={() => note.edit(fav.note ?? "")}
                aria-label={`Edit note for ${heading}`}
                className="absolute inset-0 w-full"
              />
            </div>
          ) : (
            <button
              type="button"
              id={note.openerId}
              onClick={() => note.edit("")}
              aria-label={`Add a note for ${heading}`}
              className="block min-h-11 text-left text-sm text-muted-foreground hover:text-foreground sm:min-h-0"
            >
              Add a note…
            </button>
          )}
        </div>
        <div className="mt-3 flex shrink-0 gap-2 sm:absolute sm:right-4 sm:top-4 sm:mt-0">
          {href ? (
            <Button asChild variant="link" size="sm" className="gap-1.5 px-1">
              <Link to={href} state={excerptState} aria-label={`Open ${heading}`}>
                Open
                <ArrowRight aria-hidden="true" />
              </Link>
            </Button>
          ) : null}
          <Button
            variant="ghost"
            size="icon"
            aria-label={`Remove favorite: ${heading}`}
            data-remove-saved
            title="Remove favorite"
            onClick={() => setConfirming(true)}
            disabled={busy}
          >
            <Trash2 className="h-4 w-4" />
          </Button>
          {confirming && (
            <ConfirmFavoriteRemoval
              excerpt={fav.item_type === "excerpt"}
              onOpenChange={open => { if (!busy) setConfirming(open); }}
              pending={busy}
              onConfirm={() => void handleRemove()}
              returnFocus={() => beside.current}
            />
          )}
        </div>
      </div>
    </div>
  );
}
