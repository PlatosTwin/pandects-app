import { createElement, type ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { AuthContext } from "@/contexts/AuthContext";
import NavigationDesktopMenus from "./NavigationDesktopMenus";
import Navigation from "./Navigation";
import Footer from "../Footer";
import { AuthMenu } from "../auth/AuthMenu";
import {
  DOCS_HOME_URL,
  DOCS_MCP_SETUP_URL,
  FOOTER_COLUMNS,
  LEGAL_LINKS,
  NAV_GROUPS,
  PROJECT_LINKS,
  SEARCH_LINK,
  isGroupActive,
  linkKey,
  trackedName,
} from "../navigation-links";

type AuthStatus = "loading" | "anonymous" | "authenticated";

function authValue(status: AuthStatus) {
  return {
    status,
    user:
      status === "authenticated"
        ? { id: "u1", email: "member@example.com" }
        : null,
    session_token: null,
    wakePending: false,
    refresh: async () => undefined,
    retrySession: async () => undefined,
    logout: () => undefined,
  };
}

function render(
  element: ReactElement,
  { path = "/search", auth }: { path?: string; auth?: AuthStatus } = {},
) {
  const routed = createElement(MemoryRouter, { initialEntries: [path] }, element);
  return renderToStaticMarkup(
    auth
      ? createElement(AuthContext.Provider, { value: authValue(auth) }, routed)
      : routed,
  );
}

// Pull the opening tag of the top-level trigger for a dropdown group.
function triggerTag(markup: string, label: string): string {
  const match = markup.match(
    new RegExp(`<button[^>]*>${label}<svg`),
  );
  if (!match) throw new Error(`no trigger for ${label}`);
  return match[0];
}

describe("Navigation menus", () => {
  const desktopMenus = createElement(NavigationDesktopMenus, { desktop: true });

  it("leads with Data and Explore, with Docs, About and Search after them", () => {
    const markup = render(desktopMenus);

    expect(markup).toMatch(/>Data<svg.*>Explore<svg.*>Docs<.*>About<.*>Search</);
    expect(markup).not.toContain(">Project<");
    expect(markup).toContain("/docs/guides/getting-started");
    expect(markup).toMatch(
      /href="[^"]*\/docs\/guides\/getting-started" target="_blank" rel="noopener noreferrer"/,
    );
    expect(markup).toContain("(opens in a new tab)");
    expect(markup).not.toContain('href="/examples"');
  });

  it("prioritizes MCP, the REST API and bulk data, and keeps the research pages together", () => {
    const [data, explore] = NAV_GROUPS;
    expect(data.links.slice(0, 3).map(linkKey)).toEqual([
      DOCS_MCP_SETUP_URL,
      DOCS_HOME_URL,
      "/bulk-data",
    ]);
    expect(explore.links.map(linkKey)).toEqual([
      "/agreement-index",
      "/taxonomy",
      "/trends-analyses",
      "/leaderboards",
    ]);
  });

  it("groups data access, reference material, and project updates in both menus", () => {
    for (const groups of [NAV_GROUPS, FOOTER_COLUMNS]) {
      const dividers = groups.flatMap(({ links }) =>
        links.flatMap((link, i) =>
          link.dividerAfter ? [[link.label, links[i + 1]?.label]] : [],
        ),
      );
      expect(dividers).toEqual([
        ["Bulk data", "Data schema"],
        ["Sources & methods", "Changelog"],
        ["Taxonomy", "Trends & analyses"],
      ]);
    }
    const footer = render(createElement(Footer));
    expect(footer.match(/<hr\b/g)).toHaveLength(3);
    expect(footer).toMatch(/>Bulk data<\/span><\/a><hr\b/);
    expect(footer).toMatch(/>Sources &amp; methods<\/span><\/a><hr\b/);
    expect(footer).toMatch(/>Taxonomy<\/span><\/a><hr\b/);
  });

  it("keeps the names that analytics already records for relabeled links", () => {
    const links = [...NAV_GROUPS.flatMap(({ links }) => links), ...LEGAL_LINKS];
    const renamed = links.filter((link) => trackedName(link) !== link.label);
    expect(Object.fromEntries(renamed.map((link) => [linkKey(link), trackedName(link)]))).toEqual({
      "/bulk-data": "Bulk Data",
      "/xml-schema": "XML Schema",
      "/sources-methods": "Sources & Methods",
      "/agreement-index": "Agreement Index",
      "/trends-analyses": "Trends & Analyses",
      "/privacy-policy": "Privacy Policy",
      "/license/data": "Data License",
      "/license/software": "Software License",
    });
  });

  it("marks the current top-level link with aria-current and the bottom indicator", () => {
    const markup = render(desktopMenus, { path: "/search" });
    const searchTag = markup.match(/<a[^>]*href="\/search"[^>]*>/)?.[0] ?? "";

    expect(searchTag).toContain('aria-current="page"');
    expect(searchTag).toContain("after:bg-primary");
    expect(searchTag).not.toContain("border-l-2");
  });

  it.each(NAV_GROUPS.map((group) => [group.label, group] as const))(
    "highlights only the %s trigger on one of its pages",
    (_label, group) => {
      const first = group.links.find((link) => link.kind === "internal");
      if (!first || first.kind !== "internal") throw new Error("no internal link");
      const markup = render(desktopMenus, { path: first.to });

      for (const other of NAV_GROUPS) {
        const tag = triggerTag(markup, other.label);
        if (other.id === group.id) {
          expect(tag).toContain('data-active="true"');
          expect(tag).toContain("after:bg-primary");
        } else {
          expect(tag).not.toContain('data-active="true"');
        }
      }
    },
  );

  it("offers Search without a sign-in requirement to visitors", () => {
    for (const element of [desktopMenus, createElement(Footer)]) {
      const markup = render(element, { auth: "anonymous" });
      expect(markup).toContain('href="/search"');
      expect(markup).not.toContain("(sign-in required)");
    }
  });

  it("renders only the avatar initial when signed in (Favorites lives in its menu)", () => {
    const markup = render(createElement(AuthMenu), { auth: "authenticated" });

    expect(markup).not.toContain('href="/favorites"');
    expect(markup).toContain('aria-label="Account menu for member@example.com"');
    expect(markup).toContain(">M</span>");
    expect(markup).not.toContain("member@e...");
  });

  it("renders only a sign-in link when signed out", () => {
    const markup = render(createElement(AuthMenu), { auth: "anonymous" });

    expect(markup).toContain(">Sign in<");
    expect(markup).not.toContain('href="/favorites"');
  });

  it.each(["/", "/search", "/about", "/bulk-data", "/account", "/agreement-index"])(
    "renders the real navigation before hydration on %s",
    (path) => {
      const markup = render(createElement(Navigation), { path, auth: "loading" });
      expect(markup).toMatch(/>Data<svg.*>Explore<svg.*>Docs<.*>About<.*>Search</);
      expect(markup).toContain('href="/search"');
      expect(markup).toContain('href="/about"');
      expect(markup).toContain('href="/account"');
      expect(markup).toContain(">Sign in<");
      expect(markup).toContain('aria-label="Open menu"');
      expect(markup).toContain('aria-label="Theme: Light"');
      expect(markup).not.toContain("animate-pulse");
    },
  );

  it("keeps search and theme in the compact bar without mounting the lazy account menu", () => {
    const compact = render(createElement(NavigationDesktopMenus, { desktop: false }));
    expect(compact).toContain('href="/search"');
    expect(compact).toContain('aria-label="Theme: Light"');
    expect(compact).not.toContain("animate-pulse");
    expect(compact).not.toContain(">Sign in<");
  });

  it("prerenders footer, project and legal links before navigation scripts load", () => {
    const markup = render(createElement(Footer));

    expect(markup).toContain('href="/sources-methods"');
    expect(markup).toContain('href="/feedback"');
    expect(markup).toContain('href="/support"');
    expect(markup).toContain('aria-label="Read beta notice"');
    expect(markup).toContain('/tree/main/examples');
    for (const link of NAV_GROUPS.flatMap((group) => group.links)) {
      expect(markup).toContain(`href="${linkKey(link)}"`);
    }

    for (const column of FOOTER_COLUMNS) {
      expect(markup).toContain(`>${column.heading}</h2>`);
    }
    for (const link of LEGAL_LINKS) {
      expect(markup).toContain(`href="${link.to}"`);
    }
    expect(markup).toContain('href="/license/data"');
    expect(markup).toContain('href="/license/software"');
    expect(markup).toContain("/docs/guides/changelog");
  });

  it("keeps the shared nav link definitions well-formed", () => {
    const internal = [
      SEARCH_LINK,
      ...NAV_GROUPS.flatMap((group) => group.links),
      ...PROJECT_LINKS,
    ].filter((link) => link.kind === "internal");
    const paths = internal.map((link) => (link.kind === "internal" ? link.to : ""));

    expect(new Set(paths).size).toBe(paths.length);
    for (const path of paths) {
      expect(path).toMatch(/^\/[a-z0-9-]+$/);
    }
    for (const group of NAV_GROUPS) {
      expect(isGroupActive(group, "/nowhere")).toBe(false);
    }
  });
});
