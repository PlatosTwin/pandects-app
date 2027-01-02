/**
 * Theme (light / dark / system) state.
 *
 * The stored preference and the class-toggling logic MUST stay in sync with
 * the pre-paint inline script in index.html, which applies the theme before
 * first paint (and is CSP-hashed — editing it requires regenerating
 * shared/csp-script-hashes.generated.json and the nginx.conf CSP header).
 */

import { readLocalStorage, writeLocalStorage } from "@/lib/storage";

export type ThemePreference = "light" | "dark" | "system";
export type ResolvedTheme = "light" | "dark";

/** localStorage key; first visits use Light. Mirrored by the inline script. */
export const THEME_STORAGE_KEY = "pandects-theme";

/** Browser-chrome color per theme; dark approximates the dark --cream token. */
const THEME_COLOR: Record<ResolvedTheme, string> = {
  light: "#fdfdfb",
  dark: "#181817",
};

const listeners = new Set<() => void>();
let systemMedia: MediaQueryList | null = null;

function media(): MediaQueryList {
  if (!systemMedia) {
    systemMedia = window.matchMedia("(prefers-color-scheme: dark)");
    systemMedia.addEventListener("change", () => {
      if (getThemePreference() === "system") {
        applyTheme();
      }
      notifyListeners();
    });
  }
  return systemMedia;
}

function notifyListeners(): void {
  for (const listener of listeners) {
    listener();
  }
}

let inMemoryChoice: ThemePreference | undefined;

function storedPreference(): ThemePreference {
  const stored = readLocalStorage(THEME_STORAGE_KEY);
  // A fresh tab can report a different color scheme during navigation.
  return stored === "dark" || stored === "system" ? stored : "light";
}

export function getThemePreference(): ThemePreference {
  return inMemoryChoice ?? storedPreference();
}

export function resolveTheme(
  preference: ThemePreference = getThemePreference(),
): ResolvedTheme {
  if (preference === "system") {
    return media().matches ? "dark" : "light";
  }
  return preference;
}

/** Applies the current preference to the document (class, color-scheme, theme-color). */
export function applyTheme(): void {
  const resolved = resolveTheme();
  const root = document.documentElement;
  root.classList.toggle("dark", resolved === "dark");
  // Inline style rather than a CSS rule: the pre-paint script already sets the
  // style attribute, and a class-based rule would lose to it on later toggles.
  root.style.colorScheme = resolved;
  document
    .querySelector('meta[name="theme-color"]')
    ?.setAttribute("content", THEME_COLOR[resolved]);
}

export function setThemePreference(preference: ThemePreference): void {
  writeLocalStorage(THEME_STORAGE_KEY, preference);
  // Keep the choice for this tab if the browser rejects writes.
  inMemoryChoice = storedPreference() === preference ? undefined : preference;
  applyTheme();
  notifyListeners();
}

/**
 * Subscribes to preference/system changes. Installing the subscription also
 * arms the matchMedia listener that keeps "system" live.
 */
export function subscribeTheme(listener: () => void): () => void {
  media();
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
