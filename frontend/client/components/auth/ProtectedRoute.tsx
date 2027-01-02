import { Fragment, type ReactNode } from "react";
import { createPath, Navigate, useLocation } from "react-router-dom";
import { useAuth } from "@/hooks/use-auth";
import { PROVIDER_NEXT_KEY, safeNextPath } from "@/lib/auth-next";
import { readSessionStorage } from "@/lib/storage";
import { Button } from "@/components/ui/button";

/** Home and the sign-in pages (group 1) are no place to return to. */
const NO_RETURN = /^\/(login|signup|reset-password|verify-email|auth)?([/?#]|$)/;

/**
 * Where to send a guest who pressed "Sign in" on `from`. The server accepts a
 * fragment only for search and agreements (`safe_next_path`), and otherwise
 * drops the whole path. A sign-in page passes on its own destination.
 */
function returnPath(from: unknown): string | null {
  if (typeof from !== "string") return null;
  const [noReturn, signInPage] = NO_RETURN.exec(from) ?? [];
  // The address of the provider callback does not name the destination.
  if (signInPage === "auth") return readSessionStorage(PROVIDER_NEXT_KEY);
  if (signInPage) return new URL(from, window.location.origin).searchParams.get("next");
  if (noReturn) return null;
  return /^\/(search|agreements)\b/.test(from) ? from : from.replace(/#.*/, "");
}

interface ProtectedRouteProps {
  children: ReactNode;
}

/**
 * Gates a route on an authenticated session.
 *
 * - status === "loading": renders children (pages own their own loading UI;
 *   that UI typically depends on user-derived state like wakePending).
 * - status === "unavailable": keep the URL until the session can be checked.
 * - status === "anonymous": redirects to `/login?next=<current>` so the user
 *   lands back on the protected page after sign-in. The header's "Sign in"
 *   opens `/account` and names the page to return to in the location state.
 * - otherwise: renders children.
 *
 * Pages no longer need their own `<Navigate>` guard.
 */
export function ProtectedRoute({ children }: ProtectedRouteProps) {
  const { status, user, retrySession } = useAuth();
  const location = useLocation();

  if (status === "unavailable") {
    return (
      <div className="app-frame grid justify-items-start gap-4 py-10">
        <p role="alert">We couldn’t check your session. Check your connection and try again.</p>
        <Button onClick={() => void retrySession()}>Try again</Button>
      </div>
    );
  }

  if (status === "anonymous") {
    const nextPath = safeNextPath(returnPath(location.state?.next) ?? createPath(location));
    return (
      <Navigate to={`/login?next=${encodeURIComponent(nextPath)}`} replace />
    );
  }

  return <Fragment key={user?.id}>{children}</Fragment>;
}
