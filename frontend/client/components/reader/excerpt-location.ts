interface TextPoint {
  selector: string;
  offset: number;
}

export interface ExcerptLocation {
  region: string;
  start: TextPoint;
  end: TextPoint;
}

// Find, reading options and collapsing sections all replace text nodes. Keep
// character offsets within the original paragraph instead of live DOM ranges.
function textPoint(root: Element, node: Node, offset: number): TextPoint {
  const element = node instanceof Element ? node : node.parentElement;
  const block = element?.closest("[data-anchor], [data-section-uuid], [data-reader-region]") ?? root;
  const attribute = ["data-anchor", "data-section-uuid", "data-reader-region"].find(name => block.hasAttribute(name));
  const prefix = document.createRange();
  prefix.selectNodeContents(block);
  prefix.setEnd(node, offset);
  return {
    selector: attribute ? `[${attribute}="${CSS.escape(block.getAttribute(attribute)!)}"]` : ".xml-renderer",
    offset: prefix.toString().length,
  };
}

export function locateExcerpt(root: Element, range: Range, region: string): ExcerptLocation {
  return {
    region,
    start: textPoint(root, range.startContainer, range.startOffset),
    end: textPoint(root, range.endContainer, range.endOffset),
  };
}

function resolvePoint(block: Element, offset: number, end: boolean) {
  const walker = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const length = (node as Text).length;
    if (offset < length || (end && offset === length)) return { node, offset };
    offset -= length;
  }
  return null;
}

export function excerptRange(root: Element, block: Element, location: ExcerptLocation): Range | null {
  const start = resolvePoint(block, location.start.offset, false);
  if (!start) return null;
  const endBlock = location.start.selector === location.end.selector
    ? block
    : root.querySelector(location.end.selector);
  const end = endBlock && resolvePoint(endBlock, location.end.offset, true);
  const range = document.createRange();
  range.selectNodeContents(block);
  range.setStart(start.node, start.offset);
  if (end) range.setEnd(end.node, end.offset);
  return range.collapsed ? null : range;
}
