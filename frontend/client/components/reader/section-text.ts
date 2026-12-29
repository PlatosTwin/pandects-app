import { decodeXmlEntities } from "@/lib/text-utils";
import { parseXMLContent, type XMLNode } from "@/lib/xml-parser";
export { sectionShortLabel } from "@/lib/section-heading";

const NON_BREAKING_CHARS_RE = new RegExp("[\\u00a0\\u2007\\u202f\\u2060\\ufeff]", "g");

function findSection(nodes: XMLNode[], uuid: string): XMLNode | null {
  for (const node of nodes) {
    if (node.tagName === "section" && node.uuid === uuid) return node;
    if (!node.children?.length) continue;
    const match = findSection(node.children, uuid);
    if (match) return match;
  }
  return null;
}

function bodyText(node: XMLNode): string {
  if (node.type === "text") return node.content;
  if (node.tagName === "page" || node.tagName === "pageUUID") return "";
  const text = (node.children ?? []).map(bodyText).join(" ");
  return node.tagName === "text" ? text + "\n\n" : text;
}

/**
 * Plain text of one `<section>` for "copy text": the title, a blank line,
 * then each `<text>` block as its own paragraph. Returns null when the
 * section isn't in the document.
 */
export function extractSectionPlainText(xml: string, sectionUuid: string): string | null {
  const section = findSection(parseXMLContent(xml), sectionUuid);
  if (!section) return null;
  const paragraphs = decodeXmlEntities(bodyText(section))
    .replace(NON_BREAKING_CHARS_RE, " ")
    .split(/\n{2,}/)
    .map((paragraph) => paragraph.replace(/[^\S\n]+/g, " ").replace(/\s*\n\s*/g, "\n").trim())
    .filter(Boolean);
  const heading = decodeXmlEntities(section.title ?? "").trim();
  return [heading, ...paragraphs].filter(Boolean).join("\n\n");
}
