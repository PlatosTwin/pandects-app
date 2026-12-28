import {
  DEFAULT_TITLE,
  buildSeoHeadTags,
  buildSeoPage,
  type SeoHtmlFields,
} from "@shared/seo-helpers.mjs";

export function applySeoForLocation(pathname: string, search = ""): void {
  const origin = window.location.origin;
  applySeo(getSeoForPath(pathname, search, origin));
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
