import { safeNextPath } from "@/lib/auth-next";
import { readLocalStorage, removeLocalStorage, writeLocalStorage } from "@/lib/storage";

const KEY = "pandects:reset-return";
const LIFETIME_MS = 60 * 60 * 1000;

/**
 * Where the person was going before the password reset. The emailed link opens
 * in a new tab and does not name the destination, so the browser keeps it.
 */
export function rememberResetReturn(nextPath: string): void {
  if (nextPath === "/account") removeLocalStorage(KEY);
  else writeLocalStorage(KEY, `${Date.now()} ${nextPath}`);
}

export function resetReturn(): string {
  const [, savedAt, path] = /^(\d+) (.*)$/.exec(readLocalStorage(KEY) ?? "") ?? [];
  const age = Date.now() - Number(savedAt);
  return safeNextPath(age >= 0 && age < LIFETIME_MS ? path : null);
}

export const forgetResetReturn = () => removeLocalStorage(KEY);
