/**
 * Characters that search reads as other letters: accented Latin and Greek letters
 * and combining accents, printed ligatures, and the soft hyphens that filings leave
 * inside words. Keep the accent rule equal to backend/core/text_search.py.
 */
const FOLDED = /[\u0300-\u036F\u00AD\u00C0-\u024F\u0370-\u03FF\u1E00-\u1FFF\uFB00-\uFB06]/;
const FOLDED_ALL = new RegExp(FOLDED, "g");
const COMBINING = /[\u0300-\u036F]/;

function fold(char: string) {
  if (char === "\u0153") return "oe";
  if (char === "\u0152") return "OE";
  // ø, æ and ł have no accent to drop, so they stay apart from o, ae and l.
  return char.normalize(char < "\uFB00" ? "NFD" : "NFKC").replace(/[\u0300-\u036F\u00AD]/g, "");
}

/** `text` without accents and ligatures, only for matching, never for display. */
export function foldText(text: string) {
  return text.replace(FOLDED_ALL, fold);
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
  return PRINTED.reduce((typed, [key, printed]) => typed.replace(printed, key), foldText(text));
}

/** `text` to look inside, or to look for: any run of spaces or line breaks is one space. */
export function searchText(text: string) {
  return typedText(text).trim().replace(/\s+/g, " ").toLowerCase();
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
  if (!FOLDED.test(text)) return text.matchAll(pattern);
  return foldedMatches(text, pattern);
}

function* foldedMatches(text: string, pattern: RegExp) {
  const folded = foldText(text);
  const offsets = new Uint32Array(folded.length);
  for (let i = 0, j = 0; i < text.length; i++) {
    const length = FOLDED.test(text[i]) ? fold(text[i]).length : 1;
    for (let n = 0; n < length; n++) offsets[j++] = i;
  }

  let cursor = 0;
  for (const match of folded.matchAll(pattern)) {
    if (!match[0]) continue;
    const index = offsets[match.index];
    // Both f's in a printed ﬀ occupy the same character.
    if (index < cursor) continue;
    cursor = offsets[match.index + match[0].length - 1] + 1;
    // An accent after the last letter belongs to it.
    while (cursor < text.length && COMBINING.test(text[cursor])) cursor++;
    yield { index, 0: text.slice(index, cursor) };
  }
}
