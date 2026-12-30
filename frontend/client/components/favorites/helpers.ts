import type { KeyboardEvent } from "react";
import type { components } from "@shared/api.gen";
import { buildAgreementHref, withExcerpt } from "@/lib/agreement-links";
import { isApiError } from "@/lib/api/client";
import type { Favorite, FavoriteTag } from "@/lib/favorites-api";

import type { AgreementMetadata, FavoriteFilters, Filter } from "./types";

/** The favorite as it is saved now, when a note save was refused because the note had changed. */
export function noteConflict(error: unknown): Favorite | null {
  if (!isApiError(error) || error.code !== "note_conflict") return null;
  return (JSON.parse(error.bodyText) as components["schemas"]["FavoriteNoteConflict"]).favorite;
}

type Label = Pick<FavoriteTag, "name" | "color">;

/** Only the fields that the user changed, so an older tab does not undo a newer edit of the other one. */
export function changedLabel(before: Label, after: Label): Partial<Label> {
  return {
    ...(after.name !== before.name && { name: after.name }),
    ...(after.color !== before.color && { color: after.color }),
  };
}

/**
 * Focus a control after the focused one was removed. Focus that moved elsewhere stays there,
 * and so does the page: the user can have scrolled on while a save ran.
 */
export function restoreFocus(find: () => HTMLElement | null | undefined) {
  setTimeout(() => { if (document.activeElement === document.body) find()?.focus({ preventScroll: true }); });
}

/** Where focus goes when a favorite's row is removed: the next row, the previous one, or the page. */
export function besideSavedRow(favoriteId: string): HTMLElement | null {
  const rows = Array.from(document.querySelectorAll<HTMLElement>("[data-saved-row]"));
  const isThis = (row: HTMLElement) => Boolean(row.dataset.savedRow?.startsWith(favoriteId));
  const at = rows.findIndex(isThis);
  if (at < 0) return null;
  const row = rows.slice(at).find((next) => !isThis(next)) ?? rows[at - 1];
  return row?.querySelector<HTMLElement>('[aria-label="Remove favorite"], [aria-label="Remove"]')
    ?? document.querySelector("main");
}

const FILTERS: readonly string[] = ["all", "section", "excerpt", "agreement", "tax_clause"] satisfies Filter[];

export function isNameSubmitKey(event: KeyboardEvent<HTMLInputElement>): boolean {
  // Safari can clear isComposing before the final IME keydown.
  return event.key === "Enter" && !event.nativeEvent.isComposing && event.keyCode !== 229;
}

export function isFilter(value: string): value is Filter {
  return FILTERS.includes(value);
}

export function belongsToProject(fav: Favorite, projectId: string): boolean {
  return fav.project_id === projectId || fav.project_ids.includes(projectId);
}

/**
 * Favorites that pass the project, type, tag and deal filters. Year and size
 * filters need agreement metadata: a favorite without it is left out while
 * either filter is set.
 */
export function filterFavorites(
  favorites: readonly Favorite[],
  {
    activeProjectId,
    filter,
    filters,
    agreementByUuid,
  }: {
    activeProjectId: string | null;
    filter: Filter;
    filters: FavoriteFilters;
    agreementByUuid: Record<string, AgreementMetadata | null>;
  },
): Favorite[] {
  const yearMin = filters.yearMin.trim() ? Number(filters.yearMin) : null;
  const yearMax = filters.yearMax.trim() ? Number(filters.yearMax) : null;
  const sizeMin = filters.sizeMinUsd.trim() ? Number(filters.sizeMinUsd) : null;
  const sizeMax = filters.sizeMaxUsd.trim() ? Number(filters.sizeMaxUsd) : null;
  const targetQ = filters.target.trim().toLowerCase();
  const acquirerQ = filters.acquirer.trim().toLowerCase();

  return favorites.filter((fav) => {
    if (activeProjectId !== null && !belongsToProject(fav, activeProjectId)) return false;
    if (filter !== "all" && fav.item_type !== filter) return false;
    if (filters.tagIds.length > 0) {
      const ids = new Set(fav.tags.map((t) => t.id));
      if (!filters.tagIds.every((id) => ids.has(id))) return false;
    }

    const agreement = fav.agreement_uuid
      ? (agreementByUuid[fav.agreement_uuid] ?? null)
      : null;
    const ctxTarget = (
      agreement?.target ??
      (typeof fav.context?.target === "string" ? (fav.context.target as string) : "")
    )
      .toString()
      .toLowerCase();
    const ctxAcquirer = (
      agreement?.acquirer ??
      (typeof fav.context?.acquirer === "string" ? (fav.context.acquirer as string) : "")
    )
      .toString()
      .toLowerCase();

    if (targetQ && !ctxTarget.includes(targetQ)) return false;
    if (acquirerQ && !ctxAcquirer.includes(acquirerQ)) return false;

    if (yearMin !== null || yearMax !== null) {
      const year = agreement?.year ?? null;
      if (year === null) return false;
      if (yearMin !== null && year < yearMin) return false;
      if (yearMax !== null && year > yearMax) return false;
    }
    if (sizeMin !== null || sizeMax !== null) {
      const size = agreement?.transaction_price_total ?? null;
      if (size === null) return false;
      if (sizeMin !== null && size < sizeMin) return false;
      if (sizeMax !== null && size > sizeMax) return false;
    }
    return true;
  });
}

export function hasActiveFilters(f: FavoriteFilters): boolean {
  return (
    f.tagIds.length > 0 ||
    f.yearMin.trim() !== "" ||
    f.yearMax.trim() !== "" ||
    f.sizeMinUsd.trim() !== "" ||
    f.sizeMaxUsd.trim() !== "" ||
    f.target.trim() !== "" ||
    f.acquirer.trim() !== ""
  );
}

/** Reader link for a favorite; the reader's Back button returns to `from`. */
export function favoriteHref(fav: Favorite, from: string = "/favorites"): string | null {
  const agreementUuid = fav.agreement_uuid;
  if (!agreementUuid) return null;
  const href = buildAgreementHref({
    agreementUuid,
    sectionUuid:
      fav.item_type === "section"
        ? fav.item_uuid
        : fav.item_type === "excerpt" || fav.item_type === "tax_clause"
          ? contextString(fav, "section_uuid")
          : null,
    from,
  });
  return fav.item_type === "excerpt" ? withExcerpt(href, fav.id) : href;
}

export function favoriteHeading(
  fav: Favorite,
  agreement: AgreementMetadata | null,
): string {
  const ctxTarget =
    agreement?.target ??
    (typeof fav.context?.target === "string"
      ? (fav.context.target as string)
      : null);
  const ctxAcquirer =
    agreement?.acquirer ??
    (typeof fav.context?.acquirer === "string"
      ? (fav.context.acquirer as string)
      : null);
  if (ctxTarget && ctxAcquirer) return `${ctxTarget} — ${ctxAcquirer}`;
  if (ctxTarget || ctxAcquirer) return ctxTarget ?? ctxAcquirer ?? "";
  if (fav.item_type === "excerpt") return "Agreement excerpt";
  return fav.item_uuid;
}

export function contextString(fav: Favorite, key: string): string | null {
  const value = fav.context?.[key];
  return typeof value === "string" && value.trim() ? value : null;
}

/** A `{id: label}` map saved in the favorite's context; non-string labels are dropped. */
export function contextLabels(fav: Favorite, key: string): Record<string, string> {
  const value = fav.context?.[key];
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const labels: Record<string, string> = {};
  for (const [id, label] of Object.entries(value)) {
    if (typeof label === "string" && label.trim()) labels[id] = label;
  }
  return labels;
}

export function stripXmlText(xml: string | null | undefined): string {
  if (!xml) return "";
  if (typeof DOMParser !== "undefined") {
    const parsed = new DOMParser().parseFromString(xml, "text/xml");
    const parseError = parsed.querySelector("parsererror");
    if (!parseError) return parsed.documentElement.textContent ?? "";
  }
  return xml.replace(/<[^>]*>/g, " ");
}

export function firstWords(text: string, count: number): string {
  const words = text.replace(/\s+/g, " ").trim().split(" ").filter(Boolean);
  if (words.length <= count) return words.join(" ");
  return `${words.slice(0, count).join(" ")}…`;
}
