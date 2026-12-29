const LIGATURE = /[\uFB00-\uFB06]/;

/** Expand printed Latin ligatures only for matching, never for display. */
export function expandLigatures(text: string) {
  return text.replace(/[\uFB00-\uFB06]/g, char => char.normalize("NFKC"));
}

/** Keep match positions in the original UTF-16 text used by saved passages. */
export function sourceMatches(text: string, pattern: RegExp) {
  pattern.lastIndex = 0;
  if (!LIGATURE.test(text)) return text.matchAll(pattern);
  return ligatureMatches(text, pattern);
}

function* ligatureMatches(text: string, pattern: RegExp) {
  const expanded = expandLigatures(text);
  const offsets = new Uint32Array(expanded.length);
  for (let i = 0, j = 0; i < text.length; i++) {
    const length = LIGATURE.test(text[i]) ? text[i].normalize("NFKC").length : 1;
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
