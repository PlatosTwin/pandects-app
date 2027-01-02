import { contextString, favoriteHeading } from "@/components/favorites/helpers";
import type { AgreementMetadata, SectionDetails } from "@/components/favorites/types";
import { isExcerptLocation, regionNames } from "@/components/reader/excerpt-location";
import type { Favorite } from "@/lib/favorites-api";
import { formatDateValue } from "@/lib/format-utils";
import { searchText } from "@/lib/normalized-matches";

export type GroupBy = "agreement" | "date" | "clause";

export function indexExcerpts(
  favorites: Favorite[],
  agreements: Partial<Record<string, AgreementMetadata | null>>,
  sections: Partial<Record<string, SectionDetails | null>>,
  loading: boolean,
) {
  const labels = new Map<string, string>();
  const rows = favorites.map((fav) => {
    const agreement = fav.agreement_uuid ? agreements[fav.agreement_uuid] : undefined;
    const sectionId = contextString(fav, "section_uuid");
    const detail = sectionId ? sections[sectionId] : null;
    const section = detail?.agreement_uuid === fav.agreement_uuid ? detail : null;
    const location = fav.context?.location;
    const title = contextString(fav, "section_title") ?? section?.section_title ?? section?.article_title ??
      (isExcerptLocation(location) ? regionNames[location.region] : null) ?? "Agreement text";
    const types = [...new Set(section?.section_standard_id)];
    for (const id of types) labels.set(id, section?.standard_id_labels[id] || id);
    if (!types.length) {
      if (sectionId && loading && !Object.hasOwn(sections, sectionId)) {
        labels.set(":pending", "Loading clause types…");
        types.push(":pending");
      } else if (sectionId && !section) {
        labels.set(":missing", "Clause type unavailable");
        types.push(":missing");
      } else {
        labels.set(":none", "No clause type");
        types.push(":none");
      }
    }
    return {
      fav,
      source: favoriteHeading(fav, agreement),
      target: agreement?.target ?? contextString(fav, "target"),
      acquirer: agreement?.acquirer ?? contextString(fav, "acquirer"),
      year: agreement?.year,
      unavailable: agreement === null,
      title,
      quote: contextString(fav, "quote") ?? "",
      date: fav.created_at ? formatDateValue(fav.created_at) : "Date unavailable",
      types,
    };
  });

  // Separate taxonomy branches can use the same label. Keep each ID selectable.
  const frequency = new Map<string, number>();
  for (const label of labels.values()) frequency.set(label, (frequency.get(label) ?? 0) + 1);
  const used = new Set(labels.values());
  const choices = Array.from(labels, ([id, name]) => {
    let label = name;
    if (frequency.get(name) !== 1) {
      const base = `${name} (${id})`;
      label = base;
      for (let n = 2; used.has(label); n++) label = `${base} (${n})`;
      used.add(label);
    }
    return [id, label] as const;
  });
  return {
    rows,
    labels: Object.fromEntries(choices),
    tree: Object.fromEntries<string>(choices.map(([id, name]) => [name, id])),
  };
}

export type ExcerptRow = ReturnType<typeof indexExcerpts>["rows"][number];

export function groupExcerpts(
  { rows, labels }: ReturnType<typeof indexExcerpts>,
  groupBy: GroupBy,
  clauseIds: string[],
  search: string,
) {
  const term = searchText(search);
  const groups = new Map<string, ExcerptRow[]>();
  let count = 0;
  let repeated = false;
  // The API returns newest first. Preserve that order within each group.
  for (const row of rows) {
    const types = clauseIds.length ? row.types.filter((id) => clauseIds.includes(id)) : row.types;
    if (!types.length) continue;
    if (term && ![row.source, row.title, row.quote, row.fav.note, ...row.types.map((id) => labels[id])]
      .some((text) => text && searchText(text).includes(term))) continue;
    count++;
    const keys = groupBy === "clause" ? types :
      [groupBy === "date" ? row.date : row.fav.agreement_uuid ?? row.fav.id];
    if (keys.length > 1) repeated = true;
    for (const key of keys) {
      const group = groups.get(key);
      if (group) group.push(row);
      else groups.set(key, [row]);
    }
  }
  const ordered = [...groups];
  if (groupBy === "clause") ordered.sort(([a], [b]) => labels[a].localeCompare(labels[b]));
  return { count, repeated, groups: ordered };
}
