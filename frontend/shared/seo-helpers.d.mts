import type { RouteDefinition } from "./route-manifest.mjs";

export declare const DEFAULT_TITLE: string;
export declare const OG_IMAGE_PATH: string;
export declare const OG_IMAGE_WIDTH: number;
export declare const OG_IMAGE_HEIGHT: number;
export declare const OG_IMAGE_TYPE: string;

export interface SeoConfig {
  title: string;
  description: string;
  canonical: string;
  robots: string;
  ogImage: string;
  pageType: string;
  pageName: string;
  pageDescription: string;
  status: 200 | 404;
  xRobotsTag: string | undefined;
}

export interface SeoPageWithJsonLd extends SeoConfig {
  jsonLd: string;
}

export interface JsonLdInput {
  origin: string;
  canonical: string;
  pageType: string;
  pageName: string;
  pageDescription: string;
}

/** The fields `buildSeoHtmlBlock` writes into the page head. */
export type SeoHtmlFields = Pick<
  SeoPageWithJsonLd,
  "title" | "description" | "canonical" | "robots" | "ogImage" | "jsonLd"
>;

/** One head tag: `<tag keyAttribute="key" valueAttribute="value" />`. */
export interface SeoHeadTag {
  tag: "meta" | "link";
  keyAttribute: "name" | "property" | "rel";
  key: string;
  valueAttribute: "content" | "href";
  value: string;
}

export declare function normalizePathname(pathname: string): string;
export declare function getRouteDefinition(pathname: string): RouteDefinition | null;
export declare function getSeoConfigForLocation(
  pathname: string,
  search: string | undefined,
  origin: string,
): SeoConfig;
export declare function buildJsonLd(input: JsonLdInput): {
  "@context": string;
  "@graph": Record<string, unknown>[];
};
export declare function buildSeoPage(
  pathname: string,
  search: string | undefined,
  origin: string,
): SeoPageWithJsonLd;
export declare function buildSeoHeadTags(
  seo: Pick<SeoConfig, "title" | "description" | "canonical" | "robots" | "ogImage">,
): SeoHeadTag[];
export declare function buildSeoHtmlBlock(seo: SeoHtmlFields): string;
export declare function injectSeoDocument(indexHtml: string, seo: SeoHtmlFields): string;
export declare function injectShellSeo(indexHtml: string, origin: string): string;
