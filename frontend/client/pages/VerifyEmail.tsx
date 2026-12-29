import { useEffect, useEffectEvent, useMemo, useRef, useState } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { PageShell } from "@/components/PageShell";
import { LegalAcceptancePrompt } from "@/components/auth/LegalAcceptancePrompt";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { useAuth } from "@/hooks/use-auth";
import {
  completeEmailVerification,
  finalizeZitadelWebsiteAuth,
} from "@/lib/auth-api";
import { navigateToNextPath, nextPathRequiresDocumentNavigation, safeNextPath } from "@/lib/auth-next";
import { setSessionToken } from "@/lib/auth-session";
import { takeVerificationReturn } from "@/lib/verification-return";
import { authSessionTransport } from "@/lib/auth-transport";
import { errorMessage } from "@/lib/api/client";

type VerifyState =
  | { kind: "loading" }
  | { kind: "legal"; email: string; nextPath: string }
  | { kind: "done" };

export default function VerifyEmail() {
  const { status, refresh } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const params = useMemo(() => new URLSearchParams(location.search), [location.search]);
  const nextPath = useMemo(
    () => safeNextPath(params.get("next")),
    [params],
  );
  const userId = params.get("user_id") ?? params.get("userID") ?? "";
  const code = params.get("code") ?? "";

  const [state, setState] = useState<VerifyState>({ kind: "loading" });
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [finishing, setFinishing] = useState(false);
  const [legalAccepted, setLegalAccepted] = useState(false);
  const [legalCheckedAtMs, setLegalCheckedAtMs] = useState<number | null>(null);
  const exchangeStartedRef = useRef(false);

  const finishSession = async (payload: {
    next_path: string;
    session_token?: string;
    user: { id: string };
  }) => {
    if (authSessionTransport() === "bearer") {
      if (!payload.session_token) {
        throw new Error("Missing session token.");
      }
      setSessionToken(payload.session_token);
    }
    // Refresh can render the authenticated branch before the navigation below.
    setFinishing(true);
    try {
      await refresh();
      const saved = takeVerificationReturn(payload.user.id);
      const destination = !params.has("next") && payload.next_path === "/account" && saved
        ? saved
        : payload.next_path;
      navigateToNextPath(navigate, destination, { replace: true });
    } catch (err) {
      setFinishing(false);
      throw err;
    }
  };
  const finishSessionAfterExchange = useEffectEvent(finishSession);

  useEffect(() => {
    if (finishing || status !== "authenticated" || !nextPathRequiresDocumentNavigation(nextPath)) {
      return;
    }
    navigateToNextPath(navigate, nextPath, { replace: true });
  }, [finishing, navigate, nextPath, status]);

  useEffect(() => {
    // The verification code is single-use; guard against StrictMode's
    // double-invoked effects consuming it twice in dev.
    if (exchangeStartedRef.current) return;
    exchangeStartedRef.current = true;
    const run = async () => {
      if (!userId || !code) {
        setError("The verification link is missing required information.");
        setState({ kind: "done" });
        return;
      }
      try {
        const result = await completeEmailVerification({
          user_id: userId,
          code,
          next: nextPath,
        });
        if (result.status === "legal_required") {
          setState({
            kind: "legal",
            email: result.user.email,
            nextPath: safeNextPath(result.next_path),
          });
          return;
        }
        await finishSessionAfterExchange(result);
      } catch (err) {
        setError(errorMessage(err, String(err)));
        setState({ kind: "done" });
      }
    };
    void run();
  }, [code, nextPath, userId]);

  const submitLegal = async () => {
    if (state.kind !== "legal" || !legalCheckedAtMs) return;
    setSubmitting(true);
    setError(null);
    try {
      const result = await finalizeZitadelWebsiteAuth({
        checked_at_ms: legalCheckedAtMs,
        docs: ["tos", "privacy", "license"],
      });
      await finishSession(result);
    } catch (err) {
      setError(errorMessage(err, String(err)));
    } finally {
      setSubmitting(false);
    }
  };

  if (status === "authenticated") {
    if (finishing || nextPathRequiresDocumentNavigation(nextPath)) {
      return null;
    }
    return <Navigate to={nextPath} replace />;
  }

  return (
    <PageShell
      title="Verify your email"
      description="Completing your Pandects email verification."
      layout="form"
    >
      <div className="grid gap-6">
        {error && (
          <Alert variant="destructive">
            <AlertTitle as="h2">
              {state.kind === "legal" ? "Could not finish sign-in" : "Could not verify email"}
            </AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}
        {state.kind === "legal" ? (
          <LegalAcceptancePrompt
            email={state.email}
            checked={legalAccepted}
            disabled={submitting}
            onCheckedChange={(checked) => {
              setLegalAccepted(checked);
              setLegalCheckedAtMs(checked ? Date.now() : null);
            }}
            onSubmit={() => void submitLegal()}
            submitLabel={submitting ? "Finishing sign-in…" : "Continue"}
          />
        ) : (
          <div className="border-t border-border pt-6">
            <div className="grid gap-4">
              {!error && (
                <Alert>
                  <AlertTitle as="h2">Verifying your email</AlertTitle>
                  <AlertDescription>
                    Please wait while Pandects completes your email verification.
                  </AlertDescription>
                </Alert>
              )}
              <div className="text-sm text-muted-foreground">
                <Link to="/login" className="text-primary underline underline-offset-4 hover:text-primary/80">
                  Back to sign in
                </Link>
              </div>
            </div>
          </div>
        )}
      </div>
    </PageShell>
  );
}
