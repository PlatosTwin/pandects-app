import type { ReactNode } from "react";

/**
 * The label with each match wrapped in a highlight span. `pattern` is the
 * search's own rule (`taxonomyPattern`), so the page marks what matched.
 */
export function highlightTaxonomyLabel(
  label: string,
  pattern: RegExp | null,
  renderText: (text: string) => ReactNode = (text) => text,
): ReactNode {
  if (!pattern) return renderText(label);

  // The same text as normalizeForTaxonomySearch(label), with the place of each character.
  let normalizedLabel = "";
  const indexMap: number[] = [];
  for (let i = 0; i < label.length; i += 1) {
    const isWord = /[a-z0-9]/i.test(label[i]);
    if (!isWord && (!normalizedLabel || normalizedLabel.endsWith(" "))) continue;
    normalizedLabel += isWord ? label[i].toLowerCase() : " ";
    indexMap.push(i);
  }

  const ranges = Array.from(normalizedLabel.matchAll(new RegExp(pattern, "g")), (match) => ({
    start: indexMap[match.index],
    end: indexMap[match.index + match[0].length - 1] + 1,
  }));

  if (ranges.length === 0) {
    return renderText(label);
  }

  const parts: ReactNode[] = [];
  let cursor = 0;
  ranges.forEach((range, index) => {
    if (range.start > cursor) {
      parts.push(<span key={`text-${index}`}>{renderText(label.slice(cursor, range.start))}</span>);
    }
    parts.push(
      <span
        key={`highlight-${index}`}
        className="search-hit font-medium"
      >
        {renderText(label.slice(range.start, range.end))}
      </span>,
    );
    cursor = range.end;
  });
  if (cursor < label.length) {
    parts.push(<span key="text-tail">{renderText(label.slice(cursor))}</span>);
  }
  return parts;
}
