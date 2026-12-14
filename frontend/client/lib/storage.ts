/**
 * localStorage access that never throws. Storage can be missing (prerender,
 * Node) or refuse access (private mode, blocked cookies); a read then gives
 * null and a write or remove is skipped.
 */

export function readLocalStorage(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function writeLocalStorage(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // Not persisted; callers keep working for this page view.
  }
}

export function removeLocalStorage(key: string): void {
  try {
    window.localStorage.removeItem(key);
  } catch {
    // Not persisted; callers keep working for this page view.
  }
}
