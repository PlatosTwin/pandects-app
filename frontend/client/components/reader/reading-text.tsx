import { cloneElement, isValidElement, type ReactNode } from "react";
import type { ReadingOptions } from "./reader-preferences";
import "./reading-text.css";

const PARENTHETICAL = 1;
const PERIOD = 2;

const listLabel = /^(?:[a-z]|([a-z])\1|[a-z]-\d+|\d+(?:[.-]\d+)*)\.?$/i;
// Match valid Roman numerals so an acronym like (LLC) still gets styled.
const romanLabel = /^m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})\.?$/i;

function markParentheticals(text: string, styles: Uint8Array) {
  const opens: number[] = [];
  const pairs = new Map<number, number>();
  for (const match of text.matchAll(/[()]/g)) {
    if (match[0] === "(") {
      opens.push(match.index);
    } else {
      const open = opens.pop();
      if (open !== undefined) pairs.set(open, match.index);
    }
  }

  // Paint a nested passage once, skipping enumeration even inside an aside.
  // A missing close never fades the rest of the paragraph.
  let through = -1;
  for (let i = 0; i < text.length; i++) {
    const close = text[i] === "(" ? pairs.get(i) : undefined;
    if (close !== undefined) {
      const content = text.slice(i + 1, close).trim();
      if (listLabel.test(content) || romanLabel.test(content)) {
        i = close;
        continue;
      }
      through = Math.max(through, close);
    }
    if (i <= through) styles[i] = PARENTHETICAL;
  }
}

const abbreviations = new Set([
  "mr", "mrs", "ms", "dr", "prof", "jr", "sr", "esq", "st", "vs", "etc", "al", "incl", "approx",
  "inc", "co", "corp", "ltd", "llc", "lp", "no", "nos", "sec", "secs", "art", "para", "exh", "pp",
  "reg", "regs", "rev", "treas", "dept", "div", "del", "ch", "cir", "fed", "supp",
  "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
]);

function markPeriods(text: string, styles: Uint8Array) {
  // A sentence may end inside quotes or parentheses. Requiring a boundary
  // after them also leaves decimal points and section numbers alone.
  for (const { index } of text.matchAll(/\.(?=[”"'’)\]}»]*(?:\s|$))/g)) {
    const before = text.slice(Math.max(0, index - 40), index);
    if (!before || /[\s.]$/.test(before)) continue;
    // Initials also cover the last dot of abbreviations like U.S. and e.g.
    const word = before.match(/\b[a-z]+$/i)?.[0];
    if (word && (word.length === 1 || abbreviations.has(word.toLowerCase()))) continue;
    if (/(?:^|\n)\s*(?:section\s+)?\d+(?:\.\d+)*$/i.test(before)) continue;
    styles[index] |= PERIOD;
  }
}

/** Keep links, terms and navigable marks whole. Their text children follow
 * the source in order, so we can style each leaf by its original offsets. */
export function decorateReadingText(
  text: string,
  rendered: ReactNode,
  options?: ReadingOptions,
): ReactNode {
  if (!options) return rendered;
  const { parentheticals, largePeriods } = options;
  const hasAsides = parentheticals !== "normal" && text.includes("(");
  if (!hasAsides && !(largePeriods && text.includes("."))) return rendered;

  const styles = new Uint8Array(text.length);
  if (hasAsides) markParentheticals(text, styles);
  if (largePeriods) markPeriods(text, styles);
  if (!styles.some(Boolean)) return rendered;

  let offset = 0;
  function visit(node: ReactNode): ReactNode {
    if (Array.isArray(node)) return node.map(visit);
    if (isValidElement<{ children?: ReactNode }>(node)) {
      const children = visit(node.props.children);
      return children === node.props.children ? node : cloneElement(node, {}, children);
    }
    if (typeof node !== "string") return node;

    const start = offset;
    const end = start + node.length;
    const parts: ReactNode[] = [];
    while (offset < end) {
      const from = offset;
      const style = styles[offset++];
      while (offset < end && styles[offset] === style) offset++;
      if (!style && from === start && offset === end) return node;
      const value = node.slice(from - start, offset - start);
      if (!style) {
        parts.push(value);
        continue;
      }
      const classes = [];
      if (style & PARENTHETICAL) classes.push("reader-parenthetical-" + parentheticals);
      if (style & PERIOD) classes.push("reader-period");
      parts.push(<span key={from} className={classes.join(" ")}>{value}</span>);
    }
    return parts;
  }
  return visit(rendered);
}
