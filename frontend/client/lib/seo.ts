import {
  DEFAULT_TITLE,
  buildSeoHeadTags,
  buildSeoPage,
  type SeoHtmlFields,
} from "@shared/seo-helpers.mjs";

export function applySeoForLocation(pathname: string, search = ""): void {
  const seo = getSeoForPath(pathname, search, window.location.origin);
  // The build adds facts to the served head that this code does not have, such
  // as the dataset release. Keep a head that already belongs to this address.
  const served = (selector: string, attribute: string) =>
    document.head.querySelector(selector)?.getAttribute(attribute);
  if (
    // The served address names the public host and has the id in lowercase.
    served('link[rel="canonical"]', "href")?.endsWith(new URL(seo.canonical).pathname.toLowerCase()) &&
    // Only the served page knows if an agreement belongs in search results.
    (served('meta[name="robots"]', "content") === seo.robots || pathname.startsWith("/agreements/"))
  ) return;
  applySeo(seo);
}

export function getSeoForPath(pathname: string, search: string, origin: string): SeoHtmlFields {
  const { title, description, canonical, robots, ogImage, jsonLd } = buildSeoPage(
    pathname,
    search,
    origin,
  );
  return { title, description, canonical, robots, ogImage, jsonLd };
}

export function applySeo(seo: SeoHtmlFields): void {
  document.title = seo.title || DEFAULT_TITLE;

  for (const { tag, keyAttribute, key, valueAttribute, value } of buildSeoHeadTags(seo)) {
    const element = document.head.querySelector(`${tag}[${keyAttribute}="${key}"]`)
      ?? document.createElement(tag);
    element.setAttribute(keyAttribute, key);
    element.setAttribute(valueAttribute, value);
    if (!element.isConnected) document.head.append(element);
  }

  const jsonLdScript = document.head.querySelector<HTMLScriptElement>(
    'script[type="application/ld+json"]',
  ) ?? document.createElement("script");
  jsonLdScript.type = "application/ld+json";
  jsonLdScript.textContent = seo.jsonLd;
  if (!jsonLdScript.isConnected) document.head.append(jsonLdScript);
}
