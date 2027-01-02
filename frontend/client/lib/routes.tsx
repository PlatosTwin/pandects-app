import { lazy, type LazyExoticComponent, type ComponentType } from "react";

/**
 * Canonical runtime route table.
 *
 * This is the single place to register a SPA route. Add an entry here and
 * `App.tsx` will pick it up. SEO metadata for the same path lives in
 * `shared/route-manifest.mjs`; a unit test cross-checks that every static
 * runtime path also has a manifest entry, so adding a route in one file but
 * forgetting the other fails CI instead of silently shipping a "Not Found"
 * tab title on a working page. Every new route needs both entries.
 */
export interface RouteEntry {
  path: string;
  component: LazyExoticComponent<ComponentType<unknown>>;
  /** When true, this is the catch-all; placed last regardless of array order. */
  catchAll?: boolean;
  /**
   * Frame the page renders in, so the loading placeholder matches it and
   * nothing moves sideways when the page arrives. Defaults to `data`.
   */
  shell?: RouteShell;
}

/**
 * Mirrors the PageShell layouts, plus the landing page and StatusPage. `none`
 * draws no placeholder, for full-bleed app pages (search, the reader) whose
 * frame a boxed skeleton would not match.
 */
export type RouteShell =
  | "landing"
  | "split"
  | "split-page"
  | "data"
  | "docs"
  | "docs-toc"
  | "form"
  | "settings"
  | "status"
  | "none";

const lazyPage = <T extends ComponentType<unknown>>(
  loader: () => Promise<{ default: T }>,
) => lazy(loader) as LazyExoticComponent<ComponentType<unknown>>;

// Load the session guard alongside the private page that needs it.
// Public routes can skip both downloads.
const protectedPage = (load: () => Promise<{ default: ComponentType }>) =>
  lazyPage(async () => {
    const [{ ProtectedRoute }, { default: Page }] = await Promise.all([
      import("@/components/auth/ProtectedRoute"),
      load(),
    ]);
    return { default: () => <ProtectedRoute><Page /></ProtectedRoute> };
  });

export const ROUTES: ReadonlyArray<RouteEntry> = [
  {
    path: "/",
    component: lazyPage(() => import("@/pages/Landing")),
    shell: "landing",
  },
  {
    path: "/search",
    component: lazyPage(() => import("@/pages/Search")),
    shell: "none",
  },
  {
    path: "/compare/tax",
    component: lazyPage(() => import("@/pages/TaxClauseCompare")),
  },
  {
    path: "/agreements/:agreementUuid",
    component: lazyPage(() => import("@/pages/Agreement")),
    shell: "none",
  },
  {
    path: "/agreements/year/:year",
    component: lazyPage(() => import("@/pages/AgreementYear")),
  },
  {
    path: "/agreements/:agreementUuid/transaction-structure",
    component: lazyPage(() => import("@/pages/TransactionStructure")),
    shell: "docs",
  },
  { path: "/intel/:kind/:slug", component: lazyPage(() => import("@/pages/EntityIntel")) },
  { path: "/bulk-data", component: lazyPage(() => import("@/pages/BulkData")), shell: "split" },
  {
    path: "/agreement-index",
    component: lazyPage(() => import("@/pages/AgreementIndex")),
  },
  {
    path: "/sources-methods",
    component: lazyPage(() => import("@/pages/SourcesMethods")),
    shell: "docs-toc",
  },
  {
    path: "/xml-schema",
    component: lazyPage(() => import("@/pages/XmlSchema")),
    shell: "docs-toc",
  },
  { path: "/taxonomy", component: lazyPage(() => import("@/pages/Taxonomy")) },
  {
    path: "/leaderboards",
    component: lazyPage(() => import("@/pages/Leaderboards")),
  },
  {
    path: "/trends-analyses",
    component: lazyPage(() => import("@/pages/TrendsAnalyses")),
  },
  {
    path: "/about",
    component: lazyPage(() => import("@/pages/About")),
    shell: "split",
  },
  {
    path: "/feedback",
    component: lazyPage(() => import("@/pages/Feedback")),
    shell: "split-page",
  },
  {
    path: "/support",
    component: lazyPage(() => import("@/pages/Support")),
    shell: "split",
  },
  {
    path: "/login",
    component: lazyPage(() => import("@/pages/Login")),
    shell: "form",
  },
  {
    path: "/signup",
    component: lazyPage(() => import("@/pages/Signup")),
    shell: "form",
  },
  {
    path: "/reset-password",
    component: lazyPage(() => import("@/pages/ResetPassword")),
    shell: "form",
  },
  {
    path: "/reset-password/confirm",
    component: lazyPage(() => import("@/pages/ResetPasswordConfirm")),
    shell: "form",
  },
  {
    path: "/verify-email",
    component: lazyPage(() => import("@/pages/VerifyEmail")),
    shell: "form",
  },
  {
    path: "/account",
    component: protectedPage(() => import("@/pages/Account")),
    shell: "settings",
  },
  {
    path: "/account/settings",
    component: protectedPage(() => import("@/pages/AccountSettings")),
    shell: "settings",
  },
  {
    path: "/account/excerpts",
    component: protectedPage(() => import("@/pages/SavedExcerpts")),
    shell: "settings",
  },
  {
    path: "/favorites",
    component: protectedPage(() => import("@/pages/Favorites")),
  },
  {
    path: "/privacy-policy",
    component: lazyPage(() => import("@/pages/PrivacyPolicy")),
    shell: "docs",
  },
  {
    path: "/terms",
    component: lazyPage(() => import("@/pages/Terms")),
    shell: "docs",
  },
  {
    path: "/license",
    component: lazyPage(() => import("@/pages/License")),
    shell: "docs",
  },
  {
    path: "/license/software",
    component: lazyPage(() => import("@/pages/SoftwareLicense")),
    shell: "docs",
  },
  {
    path: "/license/data",
    component: lazyPage(() => import("@/pages/DataLicense")),
    shell: "docs",
  },
  {
    path: "/auth/zitadel/callback",
    component: lazyPage(() => import("@/pages/AuthZitadelCallback")),
    shell: "form",
  },
  {
    path: "/oauth/consent",
    component: protectedPage(() => import("@/pages/OAuthConsent")),
    shell: "form",
  },
  {
    path: "*",
    component: lazyPage(() => import("@/pages/NotFound")),
    shell: "status",
    catchAll: true,
  },
] as const;

/** Static (non-dynamic, non-catch-all) paths — used by the cross-check test. */
export const STATIC_ROUTE_PATHS: ReadonlyArray<string> = ROUTES.filter(
  (r) => !r.catchAll && !r.path.includes(":"),
).map((r) => r.path);
