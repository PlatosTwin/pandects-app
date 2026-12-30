import { getDocsUrl } from "@/lib/docs-url";

export type InternalNavLink = {
  kind: "internal";
  to: string;
  label: string;
  /** The name that analytics records, where it differs from the label. */
  trackedName?: string;
  pandaTarget?: string;
};

export type ExternalNavLink = {
  kind: "external";
  href: string;
  label: string;
  pandaTarget?: string;
};

export type NavLinkItem = (InternalNavLink | ExternalNavLink) & {
  dividerAfter?: boolean;
};

export type NavGroup = {
  id: "explore" | "data";
  label: string;
  pandaTarget?: string;
  links: readonly NavLinkItem[];
};

const DOCS_BASE = `${getDocsUrl()}/docs`;

export const DOCS_HOME_URL = `${DOCS_BASE}/guides/getting-started`;
export const DOCS_MCP_URL = `${DOCS_BASE}/mcp/using`;
export const DOCS_MCP_SETUP_URL = `${DOCS_BASE}/mcp/setup`;
export const DOCS_CHANGELOG_URL = `${DOCS_BASE}/guides/changelog`;
export const GITHUB_URL = "https://github.com/PlatosTwin/pandects-app";
export const PUBLIC_MCP_URL = "https://api.pandects.org/mcp";
export const BROWSE_DEALS_HREF = "/search?mode=transactions";

export const SEARCH_LINK: InternalNavLink = {
  kind: "internal",
  to: "/search",
  label: "Search",
  pandaTarget: "nav-search",
};

export const DOCS_LINK: ExternalNavLink = {
  kind: "external",
  href: DOCS_HOME_URL,
  label: "Docs",
  pandaTarget: "nav-docs",
};

export const ABOUT_LINK: InternalNavLink = {
  kind: "internal",
  to: "/about",
  label: "About",
  pandaTarget: "nav-about",
};

export const SOURCES_METHODS: InternalNavLink = {
  kind: "internal",
  to: "/sources-methods",
  label: "Sources & methods",
  trackedName: "Sources & Methods",
};

const CHANGELOG: ExternalNavLink = {
  kind: "external",
  href: DOCS_CHANGELOG_URL,
  label: "Changelog",
};
const LICENSE: InternalNavLink = { kind: "internal", to: "/license", label: "License" };

const EXPLORE_LINKS: readonly NavLinkItem[] = [
  { kind: "internal", to: "/agreement-index", label: "Agreement index", trackedName: "Agreement Index" },
  { kind: "internal", to: "/taxonomy", label: "Taxonomy", dividerAfter: true },
  { kind: "internal", to: "/trends-analyses", label: "Trends & analyses", trackedName: "Trends & Analyses" },
  { kind: "internal", to: "/leaderboards", label: "Leaderboards" },
];

const ACCESS_LINKS: readonly NavLinkItem[] = [
  { kind: "external", href: DOCS_MCP_SETUP_URL, label: "MCP" },
  { kind: "external", href: DOCS_HOME_URL, label: "REST API" },
  { kind: "internal", to: "/bulk-data", label: "Bulk data", trackedName: "Bulk Data", dividerAfter: true },
];

const REFERENCE_LINKS: readonly NavLinkItem[] = [
  { kind: "external", href: `${DOCS_BASE}/guides/bulk-data-schema`, label: "Data schema" },
  { kind: "internal", to: "/xml-schema", label: "XML schema", trackedName: "XML Schema" },
  { kind: "external", href: `${GITHUB_URL}/tree/main/examples`, label: "API examples" },
  { ...SOURCES_METHODS, dividerAfter: true },
];

export const NAV_GROUPS: readonly NavGroup[] = [
  {
    id: "data",
    label: "Data",
    pandaTarget: "nav-bulk-data",
    links: [...ACCESS_LINKS, ...REFERENCE_LINKS, CHANGELOG, LICENSE],
  },
  { id: "explore", label: "Explore", links: EXPLORE_LINKS },
];

export const PROJECT_LINKS: readonly InternalNavLink[] = [
  ABOUT_LINK,
  { kind: "internal", to: "/feedback", label: "Feedback" },
  { kind: "internal", to: "/support", label: "Support", pandaTarget: "nav-support" },
];

export const LEGAL_LINKS: readonly InternalNavLink[] = [
  LICENSE,
  { kind: "internal", to: "/privacy-policy", label: "Privacy policy", trackedName: "Privacy Policy" },
  { kind: "internal", to: "/terms", label: "Terms" },
  { kind: "internal", to: "/license/data", label: "Data license", trackedName: "Data License" },
  { kind: "internal", to: "/license/software", label: "Software license", trackedName: "Software License" },
];

const GITHUB_LINK: ExternalNavLink = { kind: "external", href: GITHUB_URL, label: "GitHub" };
export const FOOTER_LINKS: readonly NavLinkItem[] = [LICENSE, CHANGELOG, GITHUB_LINK];

// The header loads its menus on demand. Keep these destinations in the
// prerendered footer so they also work without JavaScript.
export const FOOTER_COLUMNS: readonly { heading: string; links: readonly NavLinkItem[] }[] = [
  { heading: "Data", links: [...ACCESS_LINKS, ...REFERENCE_LINKS, CHANGELOG] },
  { heading: "Explore", links: [SEARCH_LINK, ...EXPLORE_LINKS] },
  {
    heading: "Project",
    links: [
      ...PROJECT_LINKS,
      DOCS_LINK,
      GITHUB_LINK,
      { kind: "external", href: DOCS_MCP_URL, label: "Using MCP" },
    ],
  },
  { heading: "Legal", links: LEGAL_LINKS },
];

/** Relabeling a link must not split its history in analytics. */
export function trackedName(link: NavLinkItem): string {
  return (link.kind === "internal" && link.trackedName) || link.label;
}

export function linkKey(link: NavLinkItem): string {
  return link.kind === "internal" ? link.to : link.href;
}

export function isGroupActive(group: NavGroup, pathname: string): boolean {
  return group.links.some(
    (link) => link.kind === "internal" && link.to === pathname,
  );
}
