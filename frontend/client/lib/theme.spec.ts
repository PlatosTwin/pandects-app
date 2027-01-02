// @vitest-environment jsdom
import fs from "node:fs";
import path from "node:path";
import { runInNewContext } from "node:vm";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

type MediaListener = (event: { matches: boolean }) => void;

function installMatchMedia(initialMatches: boolean) {
  let matches = initialMatches;
  const changeListeners = new Set<MediaListener>();

  const mediaQueryList = {
    get matches() {
      return matches;
    },
    media: "(prefers-color-scheme: dark)",
    addEventListener: (_event: string, listener: MediaListener) => {
      changeListeners.add(listener);
    },
    removeEventListener: (_event: string, listener: MediaListener) => {
      changeListeners.delete(listener);
    },
  };

  vi.stubGlobal(
    "matchMedia",
    vi.fn(() => mediaQueryList),
  );

  return {
    setSystemDark(next: boolean) {
      matches = next;
      for (const listener of changeListeners) {
        listener({ matches: next });
      }
    },
  };
}

// theme.ts caches the MediaQueryList across tests; import a fresh module copy
// per test so each test's matchMedia stub is the one that gets cached.
async function importTheme() {
  vi.resetModules();
  return import("./theme");
}

describe("theme", () => {
  beforeEach(() => {
    localStorage.clear();
    document.documentElement.classList.remove("dark");
    document.documentElement.style.colorScheme = "";
    document.head.innerHTML = '<meta name="theme-color" content="#fdfdfb" />';
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("keeps a first visit light even when the browser initially reports dark", async () => {
    installMatchMedia(true);
    const theme = await importTheme();

    expect(theme.getThemePreference()).toBe("light");
    expect(theme.resolveTheme()).toBe("light");
  });

  it("persists all explicit choices including system", async () => {
    installMatchMedia(false);
    const theme = await importTheme();

    theme.setThemePreference("dark");
    expect(localStorage.getItem(theme.THEME_STORAGE_KEY)).toBe("dark");
    expect(theme.getThemePreference()).toBe("dark");

    theme.setThemePreference("system");
    expect(localStorage.getItem(theme.THEME_STORAGE_KEY)).toBe("system");
    expect(theme.getThemePreference()).toBe("system");
  });

  it("keeps the toggle usable if private browsing blocks storage", async () => {
    const media = installMatchMedia(true);
    const theme = await importTheme();
    for (const method of ["getItem", "setItem", "removeItem"] as const) {
      vi.spyOn(Storage.prototype, method).mockImplementation(() => {
        throw new DOMException("Storage unavailable", "SecurityError");
      });
    }
    theme.subscribeTheme(vi.fn());
    theme.setThemePreference("light");
    expect(theme.getThemePreference()).toBe("light");
    expect(document.documentElement.style.colorScheme).toBe("light");
    media.setSystemDark(false);
    media.setSystemDark(true);
    expect(theme.resolveTheme()).toBe("light");
    theme.setThemePreference("system");
    expect(theme.resolveTheme()).toBe("dark");
  });

  it("respects a switch to System if the old choice cannot be overwritten", async () => {
    installMatchMedia(true);
    const theme = await importTheme();
    theme.setThemePreference("light");
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("Read only", "SecurityError");
    });
    theme.setThemePreference("system");
    expect(theme.getThemePreference()).toBe("system");
    expect(document.documentElement.style.colorScheme).toBe("dark");
  });

  it("ignores unknown stored values", async () => {
    installMatchMedia(false);
    const theme = await importTheme();

    localStorage.setItem(theme.THEME_STORAGE_KEY, "solarized");
    expect(theme.getThemePreference()).toBe("light");
  });

  it("applyTheme toggles the dark class, color-scheme, and theme-color", async () => {
    installMatchMedia(false);
    const theme = await importTheme();
    const root = document.documentElement;
    const themeColor = () =>
      document
        .querySelector('meta[name="theme-color"]')
        ?.getAttribute("content");

    theme.setThemePreference("dark");
    expect(root.classList.contains("dark")).toBe(true);
    expect(root.style.colorScheme).toBe("dark");
    expect(themeColor()).toBe("#181817");

    theme.setThemePreference("light");
    expect(root.classList.contains("dark")).toBe(false);
    expect(root.style.colorScheme).toBe("light");
    expect(themeColor()).toBe("#fdfdfb");
  });

  it("follows live system changes while preference is system", async () => {
    const media = installMatchMedia(false);
    const theme = await importTheme();
    const notified = vi.fn();
    theme.subscribeTheme(notified);

    theme.setThemePreference("system");
    expect(document.documentElement.classList.contains("dark")).toBe(false);

    media.setSystemDark(true);
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(notified).toHaveBeenCalled();

    // An explicit choice pins the theme regardless of system changes.
    theme.setThemePreference("light");
    media.setSystemDark(false);
    media.setSystemDark(true);
    expect(document.documentElement.classList.contains("dark")).toBe(false);
  });

  it.each([
    [false, null, "light"],
    [true, null, "light"],
    [true, "system", "dark"],
    [false, "system", "light"],
    [false, "dark", "dark"],
    [true, "light", "light"],
    [true, "blocked", "light"],
    [false, "blocked", "light"],
    [true, "invalid", "light"],
  ] as const)("keeps the first paint through startup (system dark %s, storage %s)", async (dark, stored, expected) => {
    const media = installMatchMedia(dark);
    if (stored === "blocked") {
      vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
        throw new DOMException("Storage unavailable", "SecurityError");
      });
    } else if (stored) {
      localStorage.setItem("pandects-theme", stored);
    }

    const html = fs.readFileSync(path.resolve(process.cwd(), "index.html"), "utf8");
    const script = html.match(/<script data-cfasync="false">([\s\S]*?)<\/script>/);
    expect(script?.[1]).toBeTruthy();
    expect(script!.index!).toBeLessThan(html.indexOf('rel="stylesheet"'));
    runInNewContext(script![1], { localStorage, document, window });

    const check = () => {
      expect(document.documentElement.classList.contains("dark")).toBe(expected === "dark");
      expect(document.documentElement.style.colorScheme).toBe(expected);
      expect(document.querySelector('meta[name="theme-color"]')?.getAttribute("content"))
        .toBe(expected === "dark" ? "#181817" : "#fdfdfb");
    };
    check();
    if (stored !== "system") expect(window.matchMedia).not.toHaveBeenCalled();
    const theme = await importTheme();
    const unsubscribe = theme.subscribeTheme(vi.fn());
    expect(theme.resolveTheme()).toBe(expected);
    check();
    if (stored !== "system") {
      media.setSystemDark(!dark);
      expect(theme.resolveTheme()).toBe(expected);
      check();
    }
    unsubscribe();
  });
});
