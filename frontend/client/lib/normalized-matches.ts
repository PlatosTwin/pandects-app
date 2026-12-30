/** Printed Latin ligatures, and the soft hyphens that filings leave inside words. */
const EXPANDED = /[\u00AD\uFB00-\uFB06]/;
const expand = (char: string) => char === "\u00AD" ? "" : char.normalize("NFKC");

/** Expand printed Latin ligatures only for matching, never for display. */
export function expandLigatures(text: string) {
  return text.replace(/[\u00AD\uFB00-\uFB06]/g, expand);
}

// Characters that filings print and keyboards lack, by the key that types them.
// Each stands for one key, so a match keeps its place in the printed text.
const QUOTES = {
  "'": "['\u2018\u2019\u201B\u2032\u02BC]",
  '"': '["\u201C\u201D\u201E\u201F\u2033]',
  // A Greek question mark looks the same as a semicolon.
  ";": "[;\u037E]",
};
const DASHES = "[-\u2010-\u2015\u2212]";
const PRINTED = [...Object.entries(QUOTES), ["-", DASHES]].map(
  ([key, printed]) => [key, new RegExp(printed, "g")] as const,
);

/** `text` as a keyboard types it, to compare two queries. */
export function typedText(text: string) {
  return PRINTED.reduce((typed, [key, printed]) => typed.replace(printed, key), expandLigatures(text));
}

/** Let each hyphen in an escaped literal match any printed dash. */
export function matchAnyDash(escaped: string) {
  return escaped.replaceAll("-", DASHES);
}

const anyQuote = new WeakMap<RegExp, RegExp>();

/** Let each straight or curly quote in `pattern` match either kind. */
function matchAnyQuote(pattern: RegExp) {
  let result = anyQuote.get(pattern);
  if (!result) {
    let { source } = pattern;
    for (const printed of Object.values(QUOTES)) source = source.replace(new RegExp(printed, "g"), printed);
    result = source === pattern.source ? pattern : new RegExp(source, pattern.flags);
    anyQuote.set(pattern, result);
  }
  return result;
}

/** Keep match positions in the original UTF-16 text used by saved passages. */
export function sourceMatches(text: string, literal: RegExp) {
  const pattern = matchAnyQuote(literal);
  pattern.lastIndex = 0;
  if (!EXPANDED.test(text)) return text.matchAll(pattern);
  return expandedMatches(text, pattern);
}

function* expandedMatches(text: string, pattern: RegExp) {
  const expanded = expandLigatures(text);
  const offsets = new Uint32Array(expanded.length);
  for (let i = 0, j = 0; i < text.length; i++) {
    const length = EXPANDED.test(text[i]) ? expand(text[i]).length : 1;
    for (let n = 0; n < length; n++) offsets[j++] = i;
  }

  let cursor = 0;
  for (const match of expanded.matchAll(pattern)) {
    if (!match[0]) continue;
    const index = offsets[match.index];
    // Both f's in a printed ﬀ occupy the same character.
    if (index < cursor) continue;
    cursor = offsets[match.index + match[0].length - 1] + 1;
    yield { index, 0: text.slice(index, cursor) };
  }
}
