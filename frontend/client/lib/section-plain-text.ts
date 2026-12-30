import { decodeXmlEntities } from "@/lib/text-utils";

/** Section XML to plain paragraphs: drops page markers, keeps text/definition blocks. */
export function sectionXmlToPlainText(xml: string | null | undefined): string {
  if (!xml) return "";
  const withoutPages = xml
    .replace(/<pageUUID>[\s\S]*?<\/pageUUID>/g, " ")
    .replace(/<page>[\s\S]*?<\/page>/g, " ");
  return withoutPages
    .split(/<\/(?:text|definition)>/i)
    .map((chunk) =>
      decodeXmlEntities(chunk.replace(/<[^>]+>/g, " "))
        .replace(/\s+/g, " ")
        .trim(),
    )
    .filter(Boolean)
    .join("\n");
}
