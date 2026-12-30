import { useCallback, useLayoutEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { PageShell } from "@/components/PageShell";
import { StepTitle } from "@/components/auth/StepTitle";
import { Button } from "@/components/ui/button";
import { useAuth } from "@/hooks/use-auth";
import { isApiError } from "@/lib/api/client";
import { buildLoginPathWithNext, navigateToNextPath, safeNextPath } from "@/lib/auth-next";
import { setSessionToken } from "@/lib/auth-session";
import { authSessionTransport } from "@/lib/auth-transport";
import type { McpTokenResult } from "@/lib/auth-api";
import { navigateToMcpTokenResult } from "@/lib/mcp-token-result";
import { forgetResetReturn } from "@/lib/reset-return";

interface SessionCheck {
  nextPath: string;
  phase: "checking" | "failed" | "declined";
  attempt: number;
}

// The account operation succeeded. Keep only its destination for retries.
export function useFinishSession() {
  const { refresh } = useAuth();
  const navigate = useNavigate();
  const [check, setCheck] = useState<SessionCheck | null>(null);
  const active = useRef(false);
  useLayoutEffect(() => {
    active.current = true;
    return () => { active.current = false; };
  }, []);

  const verify = useCallback(async (nextPath: string) => {
    if (active.current) {
      setCheck((last) => ({ nextPath, phase: "checking", attempt: (last?.attempt ?? 0) + 1 }));
    }
    try {
      await refresh();
    } catch (error) {
      const declined = isApiError(error) && error.status === 401;
      if (active.current) {
        setCheck((last) => last && { ...last, phase: declined ? "declined" : "failed" });
      }
      return;
    }
    if (active.current) navigateToNextPath(navigate, nextPath, { replace: true });
  }, [navigate, refresh]);

  const finishSession = useCallback((payload: { next_path: string; session_token?: string }) => {
    // A cookie response changes the session even after SPA navigation.
    // Reconcile the account, but never redirect a user who left the form.
    if (authSessionTransport() === "bearer") {
      if (!active.current) return;
      if (!payload.session_token) throw new Error("Missing session token.");
      setSessionToken(payload.session_token);
    }
    // A person who asked for a password reset can still sign in without it.
    forgetResetReturn();
    return verify(safeNextPath(payload.next_path));
  }, [verify]);

  const finishMcpToken = useCallback((result: McpTokenResult) => {
    if (active.current) navigateToMcpTokenResult(navigate, result);
  }, [navigate]);

  const openProvider = useCallback((url: string) => {
    if (active.current) window.location.assign(url);
  }, []);

  const recovery = check && (
    // A retry removes the button that was pressed, so each attempt focuses the title.
    <PageShell layout="form" title={<StepTitle key={check.attempt}>Finish signing in</StepTitle>}>
      <div className="grid gap-4 border-t pt-6">
        {check.phase === "checking" ? (
          <p role="status">Checking your session…</p>
        ) : check.phase === "declined" ? (
          <>
            <p role="alert">Your session is no longer valid. Please sign in again.</p>
            <Button asChild>
              <Link replace to={buildLoginPathWithNext(check.nextPath)}>Back to sign in</Link>
            </Button>
          </>
        ) : (
          <>
            <p role="alert">We couldn’t confirm your session. Check your connection and try again.</p>
            <Button onClick={() => void verify(check.nextPath)}>Retry session check</Button>
          </>
        )}
      </div>
    </PageShell>
  );
  return { finishSession, finishMcpToken, openProvider, recovery };
}
