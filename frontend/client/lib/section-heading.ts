// Bare integers can be part of a title. Only separate them after "Section" or "§".
const NUMBER = /^(?:(?:section|§)\s*(\d+(?:\.\d+)*[a-z]?)|(\d+(?:\.\d+)+[a-z]?))(?=$|\s|\(|[.:](?:\s|$))/i;

export function sectionShortLabel(title: string | null | undefined): string {
  const trimmed = title?.trim() || "Section";
  const match = NUMBER.exec(trimmed);
  return match ? `§${match[1] ?? match[2]}` : trimmed;
}

/** Keep the source title intact for links, copy and headings without a caption. */
export function splitSectionHeading(title: string) {
  const match = NUMBER.exec(title);
  const caption = match && title.slice(match[0].length).replace(/^[.:]?\s*/, "");
  if (!match || !caption) return { number: "", title };
  return { number: `§${match[1] ?? match[2]}`, title: caption };
}

// Articles and sections are peers in results. The reader keeps its article headings whole.
const ARTICLE = /^(?:article|art\.)\s+([ivxlcdm]+|\d+)(?!\.\d)[\s.:–—-]+/i;

export function splitSearchHeading(title: string) {
  const article = ARTICLE.exec(title);
  const caption = article && title.slice(article[0].length);
  if (!article || !caption) return splitSectionHeading(title);
  return { number: `Art. ${article[1].toUpperCase()}`, title: caption };
}
