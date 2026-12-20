/**
 * localStorage and sessionStorage access that never throws. Storage can be
 * missing (prerender, Node) or refuse access (private mode, blocked cookies,
 * a full quota); a read then gives null and a write or remove is skipped.
 */

type StorageName = "localStorage" | "sessionStorage";

function read(name: StorageName, key: string): string | null {
  try {
    return window[name].getItem(key);
  } catch {
    return null;
  }
}

function write(name: StorageName, key: string, value: string): void {
  try {
    window[name].setItem(key, value);
  } catch {
    // Not persisted; callers keep working for this page view.
  }
}

function remove(name: StorageName, key: string): void {
  try {
    window[name].removeItem(key);
  } catch {
    // Not persisted; callers keep working for this page view.
  }
}

export const readLocalStorage = (key: string) => read("localStorage", key);
export const writeLocalStorage = (key: string, value: string) =>
  write("localStorage", key, value);
export const removeLocalStorage = (key: string) => remove("localStorage", key);

export const readSessionStorage = (key: string) => read("sessionStorage", key);
export const writeSessionStorage = (key: string, value: string) =>
  write("sessionStorage", key, value);
export const removeSessionStorage = (key: string) => remove("sessionStorage", key);
