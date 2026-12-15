// TEMPORARY (access lockdown, in place since 2026-06-20, PR #112): paths whose
// pages hydrate via the locked-down data API. <AccessGate> swaps these for the
// lockdown notice for visitors who aren't signed in, so they get a clean message
// instead of API error states.
// Remove when the owner reopens public access and the backend runs with
// TEMPORARY_ACCESS_LOCKDOWN=0 in production: empty this set, then remove the
// AccessGate wiring in App.tsx and prerender/entry.tsx.
export const ACCESS_GATED_PATHS: ReadonlySet<string> = new Set([
  "/search",
  "/agreements/:agreementUuid",
  "/bulk-data",
  "/agreement-index",
  "/taxonomy",
  "/leaderboards",
  "/trends-analyses",
]);

/**
 * Dev-only bypass so local UI review can exercise the gated pages without an
 * account (pair with a backend started with TEMPORARY_ACCESS_LOCKDOWN=0).
 */
export function isAccessGateBypassed(): boolean {
  return import.meta.env.DEV && import.meta.env.VITE_DISABLE_ACCESS_GATE === "1";
}
