import { useCallback, useEffect, useEffectEvent, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Star } from "lucide-react";
import { useLocation } from "react-router-dom";

import { Button } from "@/components/ui/button";
import { FocusableButton } from "@/components/ui/focusable-button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { ConfirmFavoriteRemoval } from "@/components/favorites/ConfirmDeleteDialog";
import { CatalogStatus } from "@/components/favorites/CatalogStatus";
import { NoteSaveError, UnsavedNote } from "@/components/favorites/NoteSaveError";
import { NoteTextarea } from "@/components/favorites/NoteTextarea";
import { setFavoriteProjects } from "@/components/favorites/api";
import { noteConflict } from "@/components/favorites/helpers";
import { refreshSavedIfGone } from "@/components/favorites/refresh-saved";
import { updateFavoriteInLists } from "@/components/favorites/update-favorite-in-lists";
import { noteAfterFailure, patchNote, updateNoteDraft, warnUnsavedNote } from "@/components/favorites/use-note-draft";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useToast } from "@/hooks/use-toast";
import { errorMessage } from "@/lib/api/client";
import { buildLoginPathWithNext } from "@/lib/auth-next";
import { useAuth } from "@/hooks/use-auth";
import { useFavorites, type NoteDraft, type NoteDraftStore } from "@/contexts/FavoritesContext";
import { TagEditor } from "@/components/favorites/TagEditor";
import { TagPill, TagSwatch } from "@/components/favorites/TagPill";
import { cn } from "@/lib/utils";
import { useStarGestures } from "@/components/use-star-gestures";
import { getFavoriteTags, listFavorites, patchFavorite, type Favorite, type FavoriteItemType } from "@/lib/favorites-api";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";
import { updateFavoriteList } from "@/lib/update-favorite-list";
import { watchUnsavedText } from "@/lib/unsaved-text";

/** The next person must not see a message about the account before. */
const accountGone = (drafts: NoteDraftStore, button: HTMLElement | null) => drafts.paused && !button?.isConnected;

type FavoriteDetails = Pick<Favorite, "id" | "note" | "tags" | "project_id">;

// A new message does not push out one with an action, so this one is replaced by hand.
let signInMessage: { dismiss: () => void } | undefined;

interface StarButtonProps {
  itemType: FavoriteItemType;
  itemUuid: string;
  /** Extra context captured at star-time (search params, position, etc.). */
  context?: Record<string, unknown>;
  /** Override label for accessibility. */
  ariaLabel?: string;
  className?: string;
  size?: "sm" | "md";
  /** Extra classes for the button itself (e.g. a smaller hit area in toolbars). */
  buttonClassName?: string;
  /** Show the tag swatches under the star. Off in single-row toolbars. */
  showTagSwatches?: boolean;
  onEditorOpenChange?: (open: boolean) => void;
}

export function StarButton(props: StarButtonProps) {
  const { user } = useAuth();
  // Another user gets a new star. The first user of the page keeps this one, and its focus.
  const [owner, setOwner] = useState({ id: user?.id, key: 0 });
  if (owner.id !== user?.id) setOwner({ id: user?.id, key: owner.id ? owner.key + 1 : owner.key });
  return (
    <StarControl
      key={JSON.stringify([owner.key, props.itemType, props.itemUuid])}
      userId={user?.id}
      {...props}
    />
  );
}

function TagSwatches({ userId, favoriteId }: { userId: string; favoriteId: string }) {
  const { data: tags } = useQuery({
    queryKey: [...keys.favorites.swatches(userId), favoriteId],
    queryFn: () => getFavoriteTags(favoriteId),
    enabled: !IS_SERVER_RENDER,
    staleTime: Infinity,
    retry: false,
  });
  if (!tags?.length) return null;
  return (
    <div
      className="mt-0.5 flex max-w-12 flex-wrap justify-center gap-0.5"
      aria-label={`Tags: ${tags.map((tag) => tag.name).join(", ")}`}
    >
      {tags.slice(0, 6).map((tag) => (
        <span key={tag.id} title={tag.name}>
          <TagSwatch color={tag.color} className="h-2.5 w-2.5" />
        </span>
      ))}
    </div>
  );
}

function StarControl({
  userId,
  itemType,
  itemUuid,
  context,
  ariaLabel,
  className,
  size = "sm",
  buttonClassName,
  showTagSwatches = true,
  onEditorOpenChange,
}: StarButtonProps & { userId: string | undefined }) {
  const client = useQueryClient();
  const { toast } = useToast();
  const location = useLocation();
  const {
    isStarred,
    favoriteIdFor,
    setStar,
    cacheFavorite,
    upsertFavorite,
    deleteFavorite,
    noteDrafts,
    ensureLoaded,
    projects,
    projectCatalog,
    ensureProjectsLoaded,
    tags,
    tagCatalog,
    updateFavoriteTags,
  } = useFavorites();

  const [confirming, setConfirming] = useState(false);
  const [removing, setRemoving] = useState(false);
  const [popoverOpen, setPopoverOpen] = useState(false);
  const [original, setOriginal] = useState<(FavoriteDetails & { request: number; draft?: NoteDraft }) | null>(null);
  const openRequest = useRef(0);
  const [note, setNote] = useState("");
  // The open editor's text reaches the draft store only when the editor closes.
  const typed = popoverOpen && original !== null && Boolean(note.trim()) && note.trim() !== (original.note ?? "");
  useEffect(() => typed ? watchUnsavedText(() => true) : undefined, [typed]);
  const [savingNote, setSavingNote] = useState(false);
  const [creatingTag, setCreatingTag] = useState(false);
  const [draftTagIds, setDraftTagIds] = useState<string[]>([]);
  const [chosenProjectId, setDraftProjectId] = useState<string | null>(null);
  // Another session can remove the chosen project while this editor is open.
  const draftProjectId = projectCatalog.status !== "success" || projects.some(({ id }) => id === chosenProjectId)
    ? chosenProjectId
    : original?.project_id ?? null;
  const [optimisticStarred, setOptimisticStarred] = useState<boolean | null>(
    null,
  );
  const trigger = useRef<HTMLButtonElement>(null);
  // Read out once when a press of the star saves the item. The editor and the
  // error messages announce themselves.
  const [announcement, setAnnouncement] = useState("");
  const adding = useRef(false);
  const starred = userId ? isStarred(itemType, itemUuid) : false;
  const favoriteId = favoriteIdFor(itemType, itemUuid);
  // The optimistic value is dropped once the server state agrees with it.
  if (optimisticStarred !== null && optimisticStarred === starred) {
    setOptimisticStarred(null);
  }

  useEffect(() => {
    if (userId && itemUuid) {
      ensureLoaded(itemType, [itemUuid]);
    }
  }, [userId, itemType, itemUuid, ensureLoaded]);

  useEffect(() => {
    if (popoverOpen && userId) {
      ensureProjectsLoaded();
    }
  }, [popoverOpen, userId, ensureProjectsLoaded]);

  const displayedStarred = optimisticStarred ?? starred;
  const removedElsewhere = original?.draft?.status === "removed";

  const baseContext = useCallback(
    () => ({
      source_path: location.pathname + location.search,
      ...(context ?? {}),
      starred_at: new Date().toISOString(),
    }),
    [context, location.pathname, location.search],
  );

  const requireSignIn = useCallback(() => {
    signInMessage?.dismiss();
    const signInPath = buildLoginPathWithNext(location.pathname + location.search + location.hash);
    signInMessage = toast({
      title: "Sign in to favorite",
      description: "Sign in or create an account to star results.",
      // A plain link, because the messages are outside the router.
      action: (
        <Button asChild variant="outline" size="sm" className="shrink-0">
          <a href={signInPath} onClick={() => signInMessage?.dismiss()}>Sign in</a>
        </Button>
      ),
    });
  }, [toast, location.pathname, location.search, location.hash]);

  // The existence lookup may still be pending. Upserting an existing
  // favorite would move it to the default project before the user saves.
  const readDetails = useCallback(async (accountId: string, request: number) => {
    const rows = await client.fetchQuery({
      queryKey: keys.favorites.byType(accountId, itemType),
      queryFn: () => listFavorites(itemType),
      staleTime: 0,
      gcTime: 0,
      retry: false,
    });
    const favorite = rows.find((row) => row.item_uuid === itemUuid);
    if (favorite && request === openRequest.current) cacheFavorite(favorite);
    return favorite;
  }, [client, itemType, itemUuid, cacheFavorite]);

  const addFavorite = useCallback(async () => {
    if (!userId) {
      requireSignIn();
      return;
    }
    if (adding.current) return;
    adding.current = true;
    const button = trigger.current;
    setAnnouncement("");
    try {
      const id = favoriteIdFor(itemType, itemUuid);
      if (id) return;
      if (id === undefined) {
        const request = openRequest.current;
        const existing = await readDetails(userId, request);
        // Leaving the page does not take the press back. The editor or a session check does.
        if (noteDrafts.paused || (request !== openRequest.current && button?.isConnected)) return;
        if (existing) return setAnnouncement("Already in favorites.");
      }
      setOptimisticStarred(true);
      await upsertFavorite({
        item_type: itemType,
        item_uuid: itemUuid,
        context: baseContext(),
      });
      setAnnouncement("Added to favorites.");
    } catch (error) {
      setOptimisticStarred(null);
      if (accountGone(noteDrafts, button)) return;
      toast({
        title: "Couldn't update favorite",
        description: errorMessage(error, "Please try again."),
        variant: "destructive",
      });
    } finally {
      adding.current = false;
    }
  }, [
    userId,
    readDetails,
    itemType,
    itemUuid,
    favoriteIdFor,
    upsertFavorite,
    baseContext,
    noteDrafts,
    requireSignIn,
    toast,
  ]);

  // A click outside, Escape, or a new page closes the editor. None of them
  // discards a typed note: the next editor of this favorite shows it again.
  const keepNote = () => {
    if (!original || original.request !== openRequest.current) return;
    const { id, draft } = original;
    // A save in progress has its own draft.
    if (noteDrafts.items.get(id) !== draft || note === draft?.text) return;
    const changed = note !== (original.note ?? "") && (note.trim() || null) !== original.note;
    // The saved note is unknown after a save without an answer.
    updateNoteDraft(noteDrafts, id, changed || draft?.sent !== undefined || draft?.status === "removed" ? {
      text: note,
      editor: "",
      base: original.note,
      sent: draft?.sent,
      status: draft?.status === "conflict" || draft?.status === "removed" ? draft.status : "editing",
    } : undefined);
  };

  const closeEditor = useCallback(() => {
    openRequest.current++;
    setConfirming(false);
    setPopoverOpen(false);
    onEditorOpenChange?.(false);
  }, [onEditorOpenChange]);

  // A session recheck disconnects effects without discarding the draft.
  // Cancel reads that could create a favorite, but keep a loaded editor
  // paired with its save and retry callbacks for the same account.
  const disconnectEditor = useEffectEvent((button: HTMLButtonElement | null) => {
    if (button?.isConnected && popoverOpen && original) return;
    keepNote();
    openRequest.current++;
    setPopoverOpen(false);
    onEditorOpenChange?.(false);
  });
  useEffect(() => {
    const button = trigger.current;
    return () => disconnectEditor(button);
  }, []);

  const openFavoriteEditor = useCallback(async () => {
    if (!userId) {
      requireSignIn();
      return;
    }
    if (popoverOpen) return;
    const request = ++openRequest.current;
    setOriginal(null);
    setCreatingTag(false);
    setAnnouncement("");
    setPopoverOpen(true);
    onEditorOpenChange?.(true);
    try {
      // A save from Favorites can finish while this request still holds the old note.
      const draftsAtOpen = new Map(noteDrafts.items);
      const knownId = favoriteIdFor(itemType, itemUuid);
      let details: FavoriteDetails | undefined = await readDetails(userId, request);
      if (request !== openRequest.current) return;
      const lost = knownId && knownId !== details?.id ? noteDrafts.items.get(knownId) : undefined;
      if (!details && knownId) {
        // Another tab removed it. Do not add it back, but give an unsaved note back.
        if (!lost) {
          setStar(itemType, itemUuid, null);
          closeEditor();
          toast({ title: "This item was removed from Favorites", description: "Press the star to add it again." });
          return;
        }
        const draft: NoteDraft = { ...lost, status: "removed" };
        updateNoteDraft(noteDrafts, knownId, draft);
        setOriginal({ id: knownId, note: lost.base, tags: [], project_id: "", request, draft });
        setNote(lost.text);
        setDraftTagIds([]);
        setDraftProjectId(null);
        return;
      }
      if (!details) {
        const result = await upsertFavorite({
          item_type: itemType,
          item_uuid: itemUuid,
          context: baseContext(),
        });
        if (request !== openRequest.current) return;
        details = result.created
          ? { ...result, note: null, tags: [] }
          : await readDetails(userId, request);
      }
      if (request !== openRequest.current) return;
      if (!details) throw new Error("Favorite unavailable");
      let draft = noteDrafts.items.get(details.id);
      if (draft?.status === "saving" || draft !== draftsAtOpen.get(details.id)) {
        closeEditor();
        toast({ title: "This note is being updated", description: "Open the favorite again in a moment." });
        return;
      }
      if (lost && knownId && !draft) {
        // Another tab removed this item and added it again. The unsaved note moves along.
        updateNoteDraft(noteDrafts, knownId);
        draft = { ...lost, sent: undefined, status: "editing" };
        updateNoteDraft(noteDrafts, details.id, draft);
      }
      if (draft && draft.base !== details.note) {
        // The draft started from an older note. Show the newer one before a save replaces it.
        // This tab's own save, whose answer was lost, is not news.
        draft = details.note === draft.sent
          ? { ...draft, base: details.note }
          : { ...draft, base: details.note, sent: undefined, status: "conflict" };
        updateNoteDraft(noteDrafts, details.id, draft);
      }
      setOriginal({ ...details, request, draft });
      setNote(draft?.text ?? details.note ?? "");
      setDraftTagIds(details.tags.map((tag) => tag.id));
      setDraftProjectId(details.project_id);
    } catch (error) {
      if (request !== openRequest.current) return;
      closeEditor();
      toast({
        title: "Couldn't open favorite",
        description: errorMessage(error, "Please try again."),
        variant: "destructive",
      });
    }
  }, [
    userId,
    readDetails,
    favoriteIdFor,
    setStar,
    noteDrafts,
    popoverOpen,
    onEditorOpenChange,
    closeEditor,
    itemType,
    itemUuid,
    upsertFavorite,
    baseContext,
    requireSignIn,
    toast,
  ]);

  async function removeFavorite() {
    if (!userId || !original || removing || savingNote) return;
    setRemoving(true);
    const button = trigger.current;
    try {
      await deleteFavorite(itemType, itemUuid, original.id);
      updateFavoriteList<Favorite>(client, keys.favorites.list(userId), items =>
        items.filter(item => item.id !== original.id),
      );
      updateNoteDraft(noteDrafts, original.id);
      closeEditor();
    } catch (error) {
      if (accountGone(noteDrafts, button)) return;
      toast({ title: "Couldn't remove favorite", description: errorMessage(error, "Please try again."), variant: "destructive" });
    } finally {
      setRemoving(false);
    }
  }

  const cancelEdit = () => {
    if (original) {
      if (removedElsewhere) setStar(itemType, itemUuid, null);
      // Do not discard text that this editor did not show.
      if (noteDrafts.items.get(original.id) === original.draft) updateNoteDraft(noteDrafts, original.id);
    }
    closeEditor();
  };

  // A browser can recognize a double-click after the single-click delay.
  // Neither gesture may delete a favorite or its annotations.

  // Not natively disabled during a save: that would take focus off the star.
  const busy = optimisticStarred !== null || savingNote;
  const gestures = useStarGestures({
    signedIn: !!userId,
    onSingleClick: () => { if (!busy) void (starred ? openFavoriteEditor() : addFavorite()); },
    onOpenEditor: () => { if (!busy) void openFavoriteEditor(); },
    onLeave: () => { if (!busy && !starred && !noteDrafts.paused) void addFavorite(); },
    onSignInRequired: requireSignIn,
  });

  const handleSaveNote = useCallback(async () => {
    if (!userId || !original || savingNote || creatingTag || removedElsewhere) return;
    if (original.draft !== noteDrafts.items.get(original.id)) {
      toast({ title: "The note changed in Favorites", description: "Review the latest note before saving.", variant: "destructive" });
      return;
    }
    setSavingNote(true);
    const button = trigger.current;
    const refreshList = () => void client.invalidateQueries({ queryKey: keys.favorites.list(userId), exact: true });
    let addedTags = false;
    try {
      // Another session can remove a tag while this editor is open. Do not send its id.
      const exists = (id: string) => tagCatalog.status !== "success" || tags.some((tag) => tag.id === id);
      const existingIds = original.tags.map((tag) => tag.id);
      const additions = draftTagIds.filter(id => !existingIds.includes(id) && exists(id));
      const removals = existingIds.filter(id => !draftTagIds.includes(id) && exists(id));
      const nextNote = note.trim() || null;
      // An earlier save without an answer can have arrived. Then the old text is a change too.
      const noteChanged = original.draft?.sent !== undefined
        || (note !== (original.note ?? "") && nextNote !== original.note);
      if (noteChanged) {
        const pending: NoteDraft = {
          text: note, editor: "", base: original.note, sent: original.draft?.sent, status: "saving",
        };
        updateNoteDraft(noteDrafts, original.id, pending);
        try {
          const { favorite } = await patchNote(original.id, { note: nextNote }, pending);
          updateFavoriteInLists(client, userId, favorite, { note: favorite.note, updated_at: favorite.updated_at });
          refreshList();
        } catch (error) {
          const saved = noteConflict(error);
          if (saved) updateFavoriteInLists(client, userId, saved, { note: saved.note, updated_at: saved.updated_at });
          if (noteDrafts.items.get(original.id) === pending) {
            const failed: NoteDraft = saved
              ? { ...pending, base: saved.note, sent: undefined, status: "conflict" }
              : noteAfterFailure(pending, error, nextNote);
            updateNoteDraft(noteDrafts, original.id, failed);
            if (original.request === openRequest.current) {
              setOriginal({ ...original, note: failed.base, draft: failed });
              // The editor says why, beside the text to copy.
              if (failed.status === "removed") return;
            } else {
              warnUnsavedNote(noteDrafts, original.id);
              return;
            }
          }
          throw error;
        }
        // A later failure must not bring a successfully saved note back as a draft.
        if (noteDrafts.items.get(original.id) === pending) updateNoteDraft(noteDrafts, original.id);
      } else if (original.draft) updateNoteDraft(noteDrafts, original.id);
      if (original.request === openRequest.current) {
        setOriginal({ ...original, note: noteChanged ? nextNote : original.note, draft: undefined });
      }
      if (draftProjectId && draftProjectId !== original.project_id) {
        const { favorite } = await patchFavorite(original.id, { project_id: draftProjectId });
        // The update adds the project and keeps the others. Leave the one that this choice replaces.
        if (favorite.project_ids.includes(original.project_id)) {
          try {
            await setFavoriteProjects(original.id, favorite.project_ids.filter(id => id !== original.project_id));
          } catch {
            refreshList();
            throw new Error(`The item is now in both projects.${original.request === openRequest.current ? " Save again to finish the move." : ""}`);
          }
        }
        refreshList();
        setOriginal(current => current && { ...current, project_id: draftProjectId });
      }
      // A Favorites edit can finish after this editor opens. Only apply
      // changes made here so unrelated additions and removals survive.
      if (additions.length) {
        const fresh = await updateFavoriteTags(original.id, additions, "add");
        addedTags = true;
        if (removals.length && original.request === openRequest.current) {
          // If removing tags fails, retry only the remaining edits.
          setOriginal(current => current && { ...current, tags: fresh });
          setDraftTagIds(fresh.map(tag => tag.id).filter(id => !removals.includes(id)));
        }
      }
      if (removals.length) await updateFavoriteTags(original.id, removals, "remove");
      if (original.request !== openRequest.current) return;
      closeEditor();
      toast({ title: "Saved" });
    } catch (error) {
      if (accountGone(noteDrafts, button)) return;
      refreshSavedIfGone(client, error);
      const left = original.request !== openRequest.current;
      toast({
        title: addedTags ? "Tags added, but removal failed" : left ? "Couldn't save your changes to a favorite" : "Couldn't save",
        description: errorMessage(error, "Please try again."),
        variant: "destructive",
      });
    } finally {
      setSavingNote(false);
    }
  }, [
    original,
    userId,
    client,
    noteDrafts,
    removedElsewhere,
    savingNote,
    creatingTag,
    closeEditor,
    draftTagIds,
    draftProjectId,
    tags,
    tagCatalog.status,
    updateFavoriteTags,
    note,
    toast,
  ]);

  const draftTags = tags.filter((tag) => draftTagIds.includes(tag.id));
  if (tagCatalog.status !== "success") {
    for (const tag of original?.tags ?? []) {
      if (draftTagIds.includes(tag.id) && !draftTags.some(t => t.id === tag.id)) draftTags.push(tag);
    }
  }

  const removeDraftTag = (id: string) => setDraftTagIds((ids) => ids.filter((value) => value !== id));

  const iconSize = size === "md" ? 20 : 18;
  const defaultAriaLabel = displayedStarred
    ? "Edit favorite"
    : "Add to favorites. Press Shift Enter, Arrow Down, or touch and hold to add favorite details.";
  const title = displayedStarred
    ? "Edit or remove favorite"
    : "Add to favorites. Use Shift+Enter, Arrow Down, or touch and hold to add details.";
  const button = (
    <button
      ref={trigger}
      type="button"
      className={cn(
        "inline-flex h-11 w-11 select-none items-center justify-center rounded-md text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 aria-disabled:pointer-events-none aria-disabled:opacity-50",
        displayedStarred && "text-warning hover:text-warning",
        buttonClassName,
      )}
      aria-label={ariaLabel ?? defaultAriaLabel}
      aria-pressed={displayedStarred}
      aria-disabled={busy || undefined}
      title={title}
      onClick={gestures.onClick}
      onDoubleClick={gestures.onDoubleClick}
      onPointerDown={gestures.onPointerDown}
      onPointerUp={gestures.onPointerUp}
      onPointerCancel={gestures.onPointerCancel}
      onPointerLeave={gestures.onPointerLeave}
      onKeyDown={gestures.onKeyDown}
    >
      <Star
        size={iconSize}
        className={cn(displayedStarred ? "fill-current" : "fill-none")}
        strokeWidth={2}
        aria-hidden="true"
      />
    </button>
  );

  return (
    <div className={cn("inline-flex flex-col items-center", className)}>
      <Popover open={popoverOpen} onOpenChange={(open) => {
        if (open || savingNote || confirming) return;
        keepNote();
        closeEditor();
      }}>
        <PopoverTrigger asChild>{button}</PopoverTrigger>
        <PopoverContent
          align="end"
          aria-label="Edit favorite"
          collisionPadding={8}
          className="max-h-[var(--radix-popover-content-available-height)] w-[min(22rem,calc(100vw-2rem))] space-y-2 overflow-y-auto overscroll-contain"
          onClick={(e) => e.stopPropagation()}
        >
          {!original ? (
            <p role="status" className="text-sm">Opening…</p>
          ) : (
            <>
              <div className="text-sm font-medium">Add a note</div>
              {original.draft && (removedElsewhere || original.draft.status === "conflict") ? <NoteSaveError draft={original.draft} /> : original.draft && <UnsavedNote />}
              <NoteTextarea
                autoFocus
                aria-label="Favorite note"
                value={note}
                onChange={(e) => setNote(e.target.value)}
                onSave={handleSaveNote}
                saving={savingNote}
                placeholder="Why is this interesting? Anything to remember…"
                rows={4}
              />
              <fieldset disabled={savingNote || removing || removedElsewhere} className="min-w-0 space-y-2">
                <div className="space-y-1">
                  <div className="text-xs font-medium text-muted-foreground">
                    Tags
                  </div>
                  <TagEditor
                    selectedTagIds={draftTagIds}
                    onCreatingChange={(creating) => {
                      if (original.request === openRequest.current) setCreatingTag(creating);
                    }}
                    onTagChange={({ id }, selected) => {
                      // A tag created in a canceled editor belongs only to the catalog.
                      if (original.request !== openRequest.current) return;
                      if (selected) setDraftTagIds((ids) => ids.includes(id) ? ids : [...ids, id]);
                      else removeDraftTag(id);
                    }}
                    onTagDeleted={(id) => {
                      if (original.request !== openRequest.current) return;
                      // Deleting a catalog tag already detached it from this favorite.
                      setOriginal(current => current && { ...current, tags: current.tags.filter(tag => tag.id !== id) });
                      removeDraftTag(id);
                    }}
                    showSelectedTags={false}
                    triggerLabel={draftTagIds.length === 0 ? "Add tags" : "Edit tags"}
                    helperText="Select tags, then save."
                  />
                  {creatingTag && <p role="status" className="text-xs text-muted-foreground">Creating tag…</p>}
                  <CatalogStatus name="tags" />
                  <div className="flex min-h-7 flex-wrap items-center gap-1.5 pt-1">
                    {draftTags.length > 0 ? (
                      draftTags.map((tag) => (
                        <TagPill
                          key={tag.id}
                          name={tag.name}
                          color={tag.color}
                          onRemove={() => removeDraftTag(tag.id)}
                        />
                      ))
                    ) : draftTagIds.length === 0 ? (
                      <span className="text-xs text-muted-foreground">
                        No tags selected.
                      </span>
                    ) : null}
                  </div>
                </div>
                <div className="space-y-1">
                  <div className="text-xs font-medium text-muted-foreground">
                    Project
                  </div>
                  <Select
                    disabled={projects.length === 0}
                    value={draftProjectId ?? ""}
                    onValueChange={(value) => setDraftProjectId(value || null)}
                  >
                    <SelectTrigger
                      className="h-11 text-sm"
                      aria-label="Favorite project"
                    >
                      <SelectValue placeholder="Leave unchanged" />
                    </SelectTrigger>
                    <SelectContent>
                      {projects.map((project) => (
                        <SelectItem key={project.id} value={project.id}>
                          {project.name}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                  <CatalogStatus name="projects" />
                </div>
              </fieldset>
              <div className="flex flex-wrap justify-end gap-2">
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  className="mr-auto text-destructive"
                  aria-label="Remove favorite"
                  disabled={savingNote || removing || removedElsewhere}
                  onClick={() => setConfirming(true)}
                >
                  Remove
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  onClick={cancelEdit}
                  disabled={savingNote || removing}
                >
                  Cancel
                </Button>
                <FocusableButton
                  type="button"
                  size="sm"
                  onClick={() => void handleSaveNote()}
                  disabled={creatingTag || removing || removedElsewhere}
                  inactive={savingNote}
                >
                  {savingNote ? "Saving…" : "Save"}
                </FocusableButton>
              </div>
              {confirming && (
                <ConfirmFavoriteRemoval
                  onOpenChange={open => { if (!removing) setConfirming(open); }}
                  pending={removing}
                  onConfirm={() => void removeFavorite()}
                />
              )}
            </>
          )}
        </PopoverContent>
      </Popover>
      {userId && <span aria-live="polite" className="sr-only">{announcement}</span>}
      {showTagSwatches && userId && favoriteId ? (
        <TagSwatches userId={userId} favoriteId={favoriteId} />
      ) : null}
    </div>
  );
}
