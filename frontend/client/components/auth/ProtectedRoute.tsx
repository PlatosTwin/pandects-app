import { Fragment, type ReactNode } from "react";
import { createPath, Navigate, useLocation } from "react-router-dom";
import { useAuth } from "@/hooks/use-auth";
import { safeNextPath } from "@/lib/auth-next";
import { Button } from "@/components/ui/button";

/** Home and the sign-in pages are no place to return to. */
const NO_RETURN = /^\/(login|signup|reset-password|verify-email|auth)?([/?#]|$)/;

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
    const from: string | undefined = location.state?.next;
    const nextPath = safeNextPath(from && !NO_RETURN.test(from) ? from : createPath(location));
    return (
      <Navigate to={`/login?next=${encodeURIComponent(nextPath)}`} replace />
    );
  }

  return <Fragment key={user?.id}>{children}</Fragment>;
}
