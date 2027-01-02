/**
 * Text measuring and wrapping for transaction structure chart boxes and
 * labels. Split out of transaction-chart-layout.ts, which re-exports the
 * public names.
 */
import {
  ENTITY_ROLE_LABELS,
  ENTITY_TYPE_LABELS,
  type ChartEntity,
} from "@shared/transaction-chart";

export const NODE_W = 184;
export const NODE_H = 84;

// ── Text ──────────────────────────────────────────────────────────────────
// The layout runs without a DOM, so it estimates text widths from character
// classes. The estimates run a little wide on purpose: a box or a pill sized
// from them holds the text the browser draws.

/** Font size, line height and weight of each text in a box or a pill. */
export const BOX_TEXT = {
  caption: { size: 10, line: 13, bold: true, caps: true },
  name: { size: 13, line: 16, bold: true, caps: false },
  type: { size: 11, line: 14, bold: false, caps: false },
  pill: { size: 11, line: 13, bold: false, caps: false },
} as const;
/** Most lines each text of a box may take before it is cut short. */
export const BOX_MAX_LINES = { caption: 2, name: 4, type: 2 } as const;
/** Horizontal padding of a box: square boxes, then rounded (group) boxes. */
export const BOX_PAD_X = { square: 12, rounded: 16 } as const;
/** Space of the side dot and its gap before the caption. */
export const CAPTION_DOT_W = 12;
const BOX_PAD_Y = 10;
const BOX_TEXT_GAP = 2;
export const LABEL_PAD_X = 7;
export const LABEL_PAD_Y = 2.5;
export const LABEL_MAX_TEXT_W = 168;
export const LABEL_MAX_LINES = 2;

type TextStyle = (typeof BOX_TEXT)[keyof typeof BOX_TEXT];

const NARROW_CHARS = new Set(" il.,;:'\u2019!|()[]/-");
const SEMI_NARROW_CHARS = new Set("fjrtI1");
const WIDE_CHARS = new Set("mwMW%@&");

/** Estimated width in pixels of `text` in the given style. */
export function textWidth(text: string, style: TextStyle): number {
  let ems = 0;
  for (const raw of text) {
    const char = style.caps ? raw.toUpperCase() : raw;
    if (NARROW_CHARS.has(char)) ems += 0.3;
    else if (SEMI_NARROW_CHARS.has(char)) ems += 0.4;
    else if (WIDE_CHARS.has(char)) ems += 0.92;
    else if (char >= "A" && char <= "Z") ems += style.caps ? 0.66 : 0.7;
    else if (char >= "0" && char <= "9") ems += 0.62;
    else ems += 0.58;
  }
  // Measured against Geist in the browser, this runs about 5% wide.
  return ems * style.size * (style.bold ? 1.06 : 1) * 0.97;
}

/**
 * Greedy word wrap of `text` into lines no wider than `maxWidth`. When the
 * text needs more than `maxLines` lines, the last line ends with an ellipsis.
 */
export function wrapText(
  text: string,
  maxWidth: number,
  style: TextStyle,
  maxLines: number,
): { lines: string[]; cut: boolean } {
  const lines: string[] = [];
  let current = "";
  const words = text.split(/\s+/).filter(Boolean);
  for (const word of words) {
    const candidate = current ? `${current} ${word}` : word;
    if (textWidth(candidate, style) <= maxWidth) {
      current = candidate;
      continue;
    }
    if (current) lines.push(current);
    current = word;
    // A word wider than the line breaks where it must.
    while (textWidth(current, style) > maxWidth && current.length > 1) {
      let cut = current.length - 1;
      while (cut > 1 && textWidth(current.slice(0, cut), style) > maxWidth)
        cut -= 1;
      lines.push(current.slice(0, cut));
      current = current.slice(cut);
    }
  }
  if (current) lines.push(current);
  if (lines.length <= maxLines) return { lines, cut: false };
  const kept = lines.slice(0, maxLines);
  let last = kept[maxLines - 1];
  while (last.length > 1 && textWidth(`${last}…`, style) > maxWidth)
    last = last.slice(0, -1);
  kept[maxLines - 1] = `${last.trimEnd()}…`;
  return { lines: kept, cut: true };
}

/**
 * Like `wrapText`, but when the text takes two lines, split it at a
 * parenthesis, a semicolon or a comma where one fits, so each line reads as a
 * phrase: "Parent Common Stock" / "(Stock Election)". With no such place,
 * split where the two lines are most even, and never before a one-letter
 * word: "Domesticated Class A" / "Common Stock".
 */
export function wrapAtPhrase(
  text: string,
  maxWidth: number,
  style: TextStyle,
  maxLines: number,
): { lines: string[]; cut: boolean } {
  const wrapped = wrapText(text, maxWidth, style, maxLines);
  if (wrapped.cut || wrapped.lines.length !== 2) return wrapped;
  const words = text.split(/\s+/).filter(Boolean);
  let best: string[] | null = null;
  let bestScore = Number.POSITIVE_INFINITY;
  for (let split = 1; split < words.length; split += 1) {
    if (words[split].length === 1) continue;
    const atPhrase =
      words[split].startsWith("(") || /[;,]$/.test(words[split - 1]);
    const lines = [
      words.slice(0, split).join(" "),
      words.slice(split).join(" "),
    ];
    const width = Math.max(...lines.map((line) => textWidth(line, style)));
    const score = width - (atPhrase ? maxWidth : 0);
    if (width <= maxWidth && score < bestScore) {
      best = lines;
      bestScore = score;
    }
  }
  return best ? { lines: best, cut: false } : wrapped;
}

/** "Delaware corporation", "Cayman Islands company", or null. */
export function entityTypeLine(
  entity: Pick<ChartEntity, "entity_type" | "jurisdiction">,
): string | null {
  const type =
    entity.entity_type === "business"
      ? null
      : ENTITY_TYPE_LABELS[entity.entity_type];
  if (entity.jurisdiction && type) return `${entity.jurisdiction} ${type}`;
  if (entity.jurisdiction) return entity.jurisdiction;
  if (!type) return null;
  return type.charAt(0).toUpperCase() + type.slice(1);
}

/** The small caps line of a box: the agreement's latest term for the entity. */
export function entityCaption(node: {
  entity: Pick<ChartEntity, "term" | "role">;
  survivorTerm: string | null;
}): string {
  const base = node.entity.term ?? ENTITY_ROLE_LABELS[node.entity.role];
  return node.survivorTerm && node.survivorTerm !== base
    ? node.survivorTerm
    : base;
}

export interface BoxTextLines {
  caption: number;
  name: number;
  type: number;
  /** Some text needs more than its most lines and ends with an ellipsis. */
  cut: boolean;
}

/** How many lines each text of an entity's box takes at `NODE_W`. */
export function boxTextLines(
  entity: ChartEntity,
  survivorTerm: string | null,
): BoxTextLines {
  const rounded =
    entity.entity_type === "group" || entity.entity_type === "individual";
  const inner =
    NODE_W - 2 - 2 * (rounded ? BOX_PAD_X.rounded : BOX_PAD_X.square);
  let cut = false;
  const count = (
    text: string | null,
    width: number,
    style: TextStyle,
    max: number,
  ) => {
    if (!text) return 0;
    const wrapped = wrapText(text, width, style, max);
    cut ||= wrapped.cut;
    return wrapped.lines.length;
  };
  const lines = {
    caption: count(
      entityCaption({ entity, survivorTerm }),
      inner - CAPTION_DOT_W,
      BOX_TEXT.caption,
      BOX_MAX_LINES.caption,
    ),
    name: count(entity.name, inner, BOX_TEXT.name, BOX_MAX_LINES.name),
    type: count(
      entityTypeLine(entity),
      inner,
      BOX_TEXT.type,
      BOX_MAX_LINES.type,
    ),
  };
  return { ...lines, cut };
}

/** Height of a box that holds the given lines; never less than `NODE_H`. */
export function boxHeight(lines: BoxTextLines): number {
  const blocks = [
    lines.caption * BOX_TEXT.caption.line,
    lines.name * BOX_TEXT.name.line,
    lines.type * BOX_TEXT.type.line,
  ].filter((height) => height > 0);
  const content =
    blocks.reduce((sum, height) => sum + height, 0) +
    BOX_TEXT_GAP * Math.max(0, blocks.length - 1);
  return Math.max(NODE_H, Math.ceil(content + 2 * BOX_PAD_Y + 2));
}
