import type { ReactNode } from "react";

/**
 * The label with each match of the normalized query wrapped in a highlight
 * span. Matching ignores case and every character that is not a letter or
 * digit, as the taxonomy search does.
 */
export function highlightTaxonomyLabel(
  label: string,
  normalizedQueryValue: string,
): ReactNode {
  if (normalizedQueryValue.length === 0) {
    return label;
  }

  let normalizedLabel = "";
  const indexMap: number[] = [];
  for (let i = 0; i < label.length; i += 1) {
    const char = label[i];
    if (/[a-z0-9]/i.test(char)) {
      normalizedLabel += char.toLowerCase();
      indexMap.push(i);
    }
  }

  if (!normalizedLabel) {
    return label;
  }

  const ranges: Array<{ start: number; end: number }> = [];
  let searchStart = 0;
  while (true) {
    const matchIndex = normalizedLabel.indexOf(normalizedQueryValue, searchStart);
    if (matchIndex === -1) {
      break;
    }
    const start = indexMap[matchIndex];
    const end = indexMap[matchIndex + normalizedQueryValue.length - 1] + 1;
    ranges.push({ start, end });
    searchStart = matchIndex + normalizedQueryValue.length;
  }

  if (ranges.length === 0) {
    return label;
  }

  const parts: ReactNode[] = [];
  let cursor = 0;
  ranges.forEach((range, index) => {
    if (range.start > cursor) {
      parts.push(<span key={`text-${index}`}>{label.slice(cursor, range.start)}</span>);
    }
    parts.push(
      <span
        key={`highlight-${index}`}
        className="rounded-sm bg-primary/10 font-semibold text-foreground"
      >
        {label.slice(range.start, range.end)}
      </span>,
    );
    cursor = range.end;
  });
  if (cursor < label.length) {
    parts.push(<span key="text-tail">{label.slice(cursor)}</span>);
  }
  return parts;
}
