import { safeNextPath } from "@/lib/auth-next";

// The email opens a new tab, sometimes after the signup tab has closed.
const KEY = "pandects.verificationReturn";
const TTL = 15 * 60 * 1000;

function returnPath(value: string) {
  const path = safeNextPath(value);
  const url = new URL(path, window.location.origin);
  if (url.origin !== window.location.origin ||
      ["/verify-email", "/reset-password/confirm", "/auth/zitadel/callback"].includes(url.pathname) ||
      ["code", "token", "access_token", "session_token"].some((key) => url.searchParams.has(key))) {
    return "/account";
  }
  return path;
}

export function rememberVerificationReturn(userId: string, next: string) {
  try {
    localStorage.removeItem(KEY);
    const path = returnPath(next);
    if (userId && path !== "/account") {
      localStorage.setItem(KEY, JSON.stringify({ userId, path, expires: Date.now() + TTL }));
    }
  } catch {
    // Verification also works when this browser disallows storage.
  }
}

export function takeVerificationReturn(userId: string): string | null {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return null;
    const entry = JSON.parse(raw);
    const now = Date.now();
    if (!entry || typeof entry.path !== "string" || typeof entry.expires !== "number" ||
        entry.expires <= now || entry.expires > now + TTL) {
      localStorage.removeItem(KEY);
      return null;
    }
    // Match the app's verified user ID, never the provider ID in the URL.
    if (!userId || entry.userId !== userId) return null;
    localStorage.removeItem(KEY);
    return returnPath(entry.path);
  } catch {
    return null;
  }
}
