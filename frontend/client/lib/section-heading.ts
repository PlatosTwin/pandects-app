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
const ARTICLE = /^(?:article|art\.)\s+([a-z]+|\d+)(?!\.\d|-\w)[\s.:–—-]+/i;
// Validate the whole numeral so that a word such as "Civil" stays in the title.
const ARTICLE_NUMBER = /^(?:\d+|m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3}))$/i;

export function splitSearchHeading(title: string) {
  const article = ARTICLE.exec(title);
  const caption = article && title.slice(article[0].length);
  if (!article || !caption || !ARTICLE_NUMBER.test(article[1])) return splitSectionHeading(title);
  return { number: `Art. ${article[1].toUpperCase()}`, title: caption };
}
