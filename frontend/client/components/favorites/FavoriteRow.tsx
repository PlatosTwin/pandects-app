import { CSS } from "@dnd-kit/utilities";
import { useDraggable } from "@dnd-kit/core";
import { useCallback, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, GripVertical, Trash2 } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Textarea } from "@/components/ui/textarea";
import { TagEditor } from "@/components/favorites/TagEditor";
import { ConfirmDeleteDialog } from "./ConfirmDeleteDialog";
import { TagPill } from "@/components/favorites/TagPill";
import { useTaxonomy } from "@/hooks/use-taxonomy";
import { useToast } from "@/hooks/use-toast";
import { useFavorites } from "@/contexts/FavoritesContext";
import { indexClauseTypeLabels } from "@/lib/clause-type-index";
import { cn } from "@/lib/utils";
import {
  patchFavorite as apiPatchFavorite,
  setFavoriteTags as apiSetFavoriteTags,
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
} from "./helpers";
import {
  TYPE_LABELS,
  type AgreementMetadata,
  type SectionDetails,
} from "./types";

/** A section can carry about 25 types; the rest are counted, with their names in the tooltip. */
const MAX_TYPE_BADGES = 6;

export function FavoriteRow({
  fav,
  agreement,
  sectionDetails,
  selected,
  onSelectChange,
  onUpdated,
  onRemoved,
  onTagsChanged,
  onTagDeleted,
}: {
  fav: Favorite;
  agreement: AgreementMetadata | null;
  /** undefined = fetch pending, null = fetch failed. */
  sectionDetails: SectionDetails | null | undefined;
  selected: boolean;
  onSelectChange: (id: string, selected: boolean) => void;
  onUpdated: (next: Favorite) => void;
  onRemoved: (id: string) => void;
  onTagsChanged: (id: string, tags: FavoriteTag[]) => void;
  onTagDeleted: (tagId: string) => void;
}) {
  const { toast } = useToast();
  const { deleteFavorite } = useFavorites();
  const [editingNote, setEditingNote] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [noteDraft, setNoteDraft] = useState(fav.note ?? "");
  const [busy, setBusy] = useState(false);

  const href = favoriteHref(fav);
  const excerptState = fav.item_type === "excerpt" ? { readerExcerpt: fav.id } : undefined;
  const heading = favoriteHeading(fav, agreement);

  const handleSaveNote = useCallback(async () => {
    setBusy(true);
    try {
      const { favorite } = await apiPatchFavorite(fav.id, {
        note: noteDraft.trim() || null,
      });
      onUpdated(favorite);
      setEditingNote(false);
    } catch {
      toast({ title: "Couldn't save note", variant: "destructive" });
    } finally {
      setBusy(false);
    }
  }, [fav.id, noteDraft, onUpdated, toast]);

  const handleRemove = useCallback(async () => {
    setBusy(true);
    try {
      await deleteFavorite(fav.item_type, fav.item_uuid, fav.id);
      onRemoved(fav.id);
    } catch {
      toast({ title: "Couldn't remove favorite", variant: "destructive" });
    } finally {
      setBusy(false);
    }
  }, [deleteFavorite, fav.id, fav.item_type, fav.item_uuid, onRemoved, toast]);

  const handleChangeTags = useCallback(
    async (nextTagIds: string[]) => {
      setBusy(true);
      try {
        const fresh = await apiSetFavoriteTags(fav.id, nextTagIds);
        onTagsChanged(fav.id, fresh);
      } catch {
        toast({ title: "Couldn't update tags", variant: "destructive" });
      } finally {
        setBusy(false);
      }
    },
    [fav.id, onTagsChanged, toast],
  );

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
  const { attributes, listeners, setNodeRef, transform, isDragging } =
    useDraggable({
      id: fav.id,
      data: { favoriteId: fav.id, projectId: fav.project_id },
    });
  const style = {
    transform: CSS.Translate.toString(transform),
  };

  return (
    <div
      ref={setNodeRef}
      style={style}
      className={cn(
        "relative transition-colors [contain-intrinsic-size:auto_10rem] [content-visibility:auto]",
        selected ? "bg-primary/5 shadow-[inset_3px_0_0_0_hsl(var(--primary))]" : "hover:bg-muted/50",
        isDragging && "z-10 bg-card opacity-90 shadow-overlay ring-2 ring-primary",
      )}
    >
      <div className="relative p-4">
        <div className="min-w-0 space-y-2">
          <div className="flex flex-wrap items-center gap-1.5 tabular-nums sm:pr-36">
            <button
              type="button"
              className="inline-flex h-10 w-10 cursor-grab items-center justify-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground active:cursor-grabbing sm:h-6 sm:w-6"
              aria-label="Drag favorite to project"
              title="Drag to project"
              {...attributes}
              {...listeners}
            >
              <GripVertical className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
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
              selectedTagIds={fav.tags.map((t) => t.id)}
              onChange={(nextTagIds) => void handleChangeTags(nextTagIds)}
              onTagDeleted={onTagDeleted}
              showSelectedTags={false}
              triggerLabel={fav.tags.length === 0 ? "Add tags" : "Edit tags"}
            />
            {fav.tags.map((t) => (
              <TagPill
                key={t.id}
                name={t.name}
                color={t.color}
                onRemove={() =>
                  void handleChangeTags(
                    fav.tags
                      .filter((tag) => tag.id !== t.id)
                      .map((tag) => tag.id),
                  )
                }
              />
            ))}
          </div>

          {editingNote ? (
            <div className="space-y-2">
              <Textarea
                autoFocus
                aria-label={`Note for ${heading}`}
                value={noteDraft}
                onChange={(e) => setNoteDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    if (!busy) void handleSaveNote();
                  }
                }}
                rows={3}
                placeholder="Add a note… (Enter to save, Shift+Enter for newline)"
              />
              <div className="flex gap-2">
                <Button
                  size="sm"
                  onClick={() => void handleSaveNote()}
                  disabled={busy}
                >
                  {busy ? "Saving…" : "Save"}
                </Button>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => {
                    setEditingNote(false);
                    setNoteDraft(fav.note ?? "");
                  }}
                  disabled={busy}
                >
                  Cancel
                </Button>
              </div>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => setEditingNote(true)}
              aria-label="Edit note"
              className="block min-h-11 max-w-full whitespace-pre-wrap wrap-break-word text-left text-sm text-muted-foreground hover:text-foreground sm:min-h-0"
            >
              {fav.note ?? "Add a note…"}
            </button>
          )}
        </div>
        <div className="mt-3 flex shrink-0 gap-2 sm:absolute sm:right-4 sm:top-4 sm:mt-0">
          {href ? (
            <Button asChild variant="link" size="sm" className="gap-1.5 px-1">
              <Link to={href} state={excerptState}>
                Open
                <ArrowRight aria-hidden="true" />
              </Link>
            </Button>
          ) : null}
          <Button
            variant="ghost"
            size="icon"
            aria-label="Remove favorite"
            title="Remove favorite"
            onClick={() => fav.item_type === "excerpt" ? setConfirming(true) : void handleRemove()}
            disabled={busy}
          >
            <Trash2 className="h-4 w-4" />
          </Button>
          {confirming && (
            <ConfirmDeleteDialog
              open
              onOpenChange={open => { if (!busy) setConfirming(open); }}
              title="Remove this excerpt?"
              description="This also removes the passage and its note from Saved excerpts."
              confirmLabel="Remove excerpt"
              pending={busy}
              onConfirm={() => void handleRemove()}
            />
          )}
        </div>
      </div>
    </div>
  );
}
