// @vitest-environment jsdom
/**
 * Hydrates every prerendered page with the real browser app. A mismatch here
 * is what users see as a flash of the page, then a blank screen: React drops
 * the server HTML and re-renders the whole root from scratch. The prerender
 * once lacked the toaster, so every prerendered page failed this way.
 */
import { act } from "react";
import { hydrateRoot, type Root } from "react-dom/client";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { PRERENDER_ROUTES } from "@shared/route-manifest.mjs";

// The software license page imports the repo-root LICENSE.md, which the test
// server may refuse to read from outside frontend/. It is static markdown,
// rendered identically on both sides, so a stub stands in for it.
vi.mock("@/pages/SoftwareLicense", () => ({
  default: () => <p>License text.</p>,
}));

const MISMATCH = /hydrat|did not match|server html|server rendered/i;

(
  globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }
).IS_REACT_ACT_ENVIRONMENT = true;

/** Globals that a browser has and the Node process of the build does not. */
const BROWSER_GLOBALS = ["window", "document", "localStorage", "sessionStorage", "location"];

/** The server sends the bare page's HTML for these too, whatever the parameters. */
const URLS_WITH_PARAMS = [
  "/search?mode=tax",
  "/search?mode=transactions",
  "/search?standard_id=ma.governing_law",
  "/taxonomy?tab=tax",
  "/taxonomy?node=ma.governing_law",
];

function matchesWidth(query: string, width: number): boolean {
  const min = /min-width:\s*(\d+)px/.exec(query);
  const max = /max-width:\s*(\d+)px/.exec(query);
  if (!min && !max) return false;
  return (!min || width >= Number(min[1])) && (!max || width <= Number(max[1]));
}

const prerendered = new Map<string, string>();
const agreementShells: string[] = [];
let App: typeof import("@/App").App;

// The build prerenders in Node, where `window` does not exist and queries are
// switched off. Render the pages the same way here, then load the app again as
// a browser would: a module that checks for `window` when it loads must give
// each side its own answer.
// Limit: `resetModules` does not reload packages in node_modules, so a package
// that makes the same check keeps its server answer in both halves.
beforeAll(async () => {
  for (const name of BROWSER_GLOBALS) vi.stubGlobal(name, undefined);
  // Built on New Year's Eve, opened on New Year's Day: anything that renders
  // the date must not fail hydration when the two differ.
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(new Date(2026, 11, 31, 23, 59));
  try {
    const { renderAgreementShell, renderPage } = await import("../../prerender/entry");
    for (const { pathname } of PRERENDER_ROUTES) {
      prerendered.set(pathname, renderPage(pathname));
    }
    agreementShells.push(renderAgreementShell("/agreements/x"), renderAgreementShell("/agreements/year/x"));
  } finally {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  }
  vi.resetModules();
  ({ App } = await import("@/App"));
}, 60_000);

let root: Root | null = null;

afterEach(() => {
  act(() => root?.unmount());
  root = null;
  document.body.innerHTML = "";
  vi.restoreAllMocks();
  vi.useRealTimers();
});

function openBrowser(screen: string) {
  // No network in tests: every request fails fast, as an API outage would.
  vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("offline"));
  // jsdom has no matchMedia; a light, no-preference browser.
  const width = screen === "phone" ? 390 : 1280;
  window.matchMedia = (query: string) =>
    ({
      matches: matchesWidth(query, width),
      media: query,
      onchange: null,
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
      addListener: () => undefined,
      removeListener: () => undefined,
      dispatchEvent: () => false,
    }) as MediaQueryList;
}

function placeHtml(url: string, html: string) {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(new Date(2027, 0, 1, 0, 1));
  window.history.replaceState(null, "", url);
  const container = document.createElement("div");
  container.id = "root";
  container.innerHTML = html;
  document.body.appendChild(container);
  return container;
}

/** What React reports while the app takes over the page. */
async function hydrate(container: HTMLElement, app: React.ReactNode) {
  const problems: string[] = [];
  vi.spyOn(console, "error").mockImplementation((...args: unknown[]) => {
    const message = args.map(String).join(" ");
    if (MISMATCH.test(message)) problems.push(message.slice(0, 300));
  });

  await act(async () => {
    root = hydrateRoot(container, app, {
      onRecoverableError: (error) =>
        problems.push(String(error).slice(0, 300)),
    });
  });
  // Let the lazy page chunk resolve so its subtree hydrates too.
  for (let tick = 0; tick < 20; tick += 1) {
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 10));
    });
  }
  return problems;
}

describe("prerendered pages", () => {
  it.each(
    [...PRERENDER_ROUTES.map((route) => route.pathname), ...URLS_WITH_PARAMS].flatMap((url) => [
      { url, screen: "desktop" },
      { url, screen: "phone" },
    ]),
  )(
    "$url hydrates without a mismatch on a $screen",
    async ({ url, screen }) => {
      const { pathname } = new URL(url, "https://example.com");
      openBrowser(screen);
      const container = placeHtml(url, prerendered.get(pathname)!);
      expect(await hydrate(container, <App />)).toEqual([]);
    },
    20_000,
  );
});

it.each([["/agreements/0fda38e0-7c88-50ad-ae06-b69ce29d868e", 0], ["/agreements/year/2023", 1]] as const)(
  "%s keeps what nginx put into the page",
  async (url, shell) => {
    openBrowser("desktop");
    const page = `<div class="agreement-page" data-path="${url}"><h1>Served deal</h1></div>`;
    const container = placeHtml(url, agreementShells[shell].replace('<div id="served-page"></div>', `<div id="served-page">${page}</div>`));
    // The app reads the served page when its code loads.
    vi.resetModules();
    const { App: LoadedApp } = await import("@/App");
    expect(await hydrate(container, <LoadedApp />)).toEqual([]);
    expect(container.querySelector("#served-page h1")?.textContent).toBe("Served deal");
  },
  60_000,
);
