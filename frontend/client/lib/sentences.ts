/** Words that a period follows without an end of the sentence. */
const ABBREVIATIONS = new Set([
  "mr", "mrs", "ms", "messrs", "dr", "prof", "jr", "sr", "esq", "st", "vs", "etc", "al", "incl", "approx",
  "inc", "co", "corp", "ltd", "llc", "lp", "ltda", "pty", "sdn", "no", "nos", "sec", "secs", "ss", "art", "para", "exh", "pp",
  "reg", "regs", "rev", "rul", "proc", "pub", "stat", "et", "seq", "treas", "dept", "div", "del", "ch", "cir", "fed", "supp",
  "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
]);

/** Whether the period at `index` ends a sentence, and not an abbreviation, an initial, or a list label. */
export function endsSentence(text: string, index: number): boolean {
  const before = text.slice(Math.max(0, index - 40), index);
  if (!before || /[\s.]$/.test(before)) return false;
  // Initials also cover the last dot of abbreviations like U.S. and e.g.
  const word = before.match(/\b[a-z]+$/i)?.[0];
  if (word && (word.length === 1 || ABBREVIATIONS.has(word.toLowerCase()))) return false;
  return !/(?:^|\n)\s*(?:section\s+)?\d+(?:\.\d+)*$/i.test(before);
}
