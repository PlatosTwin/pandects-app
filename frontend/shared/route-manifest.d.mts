export type RouteRenderStrategy = "prerender" | "runtime";

export type RouteChangefreq = "daily" | "weekly" | "monthly" | "yearly";

/** A route after `defineRoute` fills in its defaults. */
export interface RouteDefinition {
  pathname: string;
  title: string;
  description: string;
  pageType: string;
  pageName: string;
  pageDescription: string;
  robots: string;
  renderStrategy: RouteRenderStrategy;
  indexable: boolean;
  queryRobots: string;
  sitemap: boolean;
  releaseData?: boolean;
  /** Set on every route with `renderStrategy: "prerender"`. */
  prerenderFilename?: string;
  changefreq?: RouteChangefreq;
  priority?: string;
}

/** A route with a path parameter, matched by `pattern`. */
export interface DynamicRouteDefinition extends RouteDefinition {
  pattern: RegExp;
}

export declare const INDEX_FOLLOW: string;
export declare const NOINDEX: string;
export declare const NOINDEX_FOLLOW: string;
export declare const ROUTE_MANIFEST: RouteDefinition[];
export declare const DYNAMIC_ROUTES: DynamicRouteDefinition[];
export declare const ROUTE_DEFINITION_BY_PATH: Map<string, RouteDefinition>;
export declare const SITEMAP_ROUTES: RouteDefinition[];
export declare const PRERENDER_ROUTES: RouteDefinition[];
