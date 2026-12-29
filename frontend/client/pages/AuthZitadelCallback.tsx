import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { PageShell } from "@/components/PageShell";
import { Button } from "@/components/ui/button";
import { LegalAcceptancePrompt } from "@/components/auth/LegalAcceptancePrompt";
import { LoadingSpinner } from "@/components/ui/loading-spinner";
import {
  completeZitadelWebsiteAuth,
  finalizeZitadelWebsiteAuth,
  type McpTokenResult,
} from "@/lib/auth-api";
import { useFinishSession } from "@/components/auth/SessionRecovery";
import { safeNextPath } from "@/lib/auth-next";
import { navigateToMcpTokenResult } from "@/lib/mcp-token-result";
import {
  AUTH_WAKEUP_MESSAGE,
  isAuthWakeupError,
  prewarmAuthBackend,
  shouldHandleAuthWakeupMessage,
  withAuthWakeRetry,
} from "@/lib/auth-wake";
import { errorMessage } from "@/lib/api/client";

type CallbackState =
  | { kind: "working" }
  | { kind: "error"; message: string }
  | { kind: "legal"; email: string; nextPath: string };

export default function AuthZitadelCallback() {
  const navigate = useNavigate();
  const { finishSession, recovery } = useFinishSession();
  const [state, setState] = useState<CallbackState>({ kind: "working" });
  const [legalAccepted, setLegalAccepted] = useState(false);
  const [legalCheckedAtMs, setLegalCheckedAtMs] = useState<number | null>(null);
  const [submittingLegal, setSubmittingLegal] = useState(false);
  const [wakePending, setWakePending] = useState(false);
  const exchangeStartedRef = useRef(false);

  const search = useMemo(() => window.location.search, []);

  useEffect(() => {
    // The OAuth code / intent token is single-use; guard against StrictMode's
    // double-invoked effects consuming it twice in dev.
    if (exchangeStartedRef.current) return;
    exchangeStartedRef.current = true;

    const finishMcpToken = async (payload: McpTokenResult) => {
      navigateToMcpTokenResult(navigate, payload);
    };

    const handleCallback = async () => {
      try {
        await prewarmAuthBackend();
        const params = new URLSearchParams(search);
        const oauthError = params.get("error");
        const oauthDescription = params.get("error_description");
        if (oauthError) {
          throw new Error(oauthDescription ?? oauthError);
        }
        const code = params.get("code");
        const callbackState = params.get("state");
        const intentId =
          params.get("intentId") ??
          params.get("intentID") ??
          params.get("intent_id") ??
          params.get("id");
        const intentToken = params.get("token") ?? params.get("intent_token");
        const userId =
          params.get("userId") ?? params.get("userID") ?? params.get("user_id");
        const hasOAuthCode = Boolean(code && callbackState);
        const hasIntent = Boolean(intentId && intentToken);
        if (!hasOAuthCode && !hasIntent) {
          throw new Error("Missing auth provider authorization response.");
        }

        window.history.replaceState(
          null,
          document.title,
          window.location.pathname,
        );

        const result = await withAuthWakeRetry(async () => {
          try {
            return hasIntent
              ? await completeZitadelWebsiteAuth({
                  intent_id: intentId!,
                  intent_token: intentToken!,
                  ...(userId ? { user_id: userId } : {}),
                })
              : await completeZitadelWebsiteAuth({
                  code: code!,
                  state: callbackState!,
                });
          } catch (error) {
            if (isAuthWakeupError(error)) {
              setWakePending(true);
            }
            throw error;
          }
        });
        setWakePending(false);
        if (result.status === "mcp_token") {
          await finishMcpToken(result);
          return;
        }
        if (result.status === "legal_required") {
          setState({
            kind: "legal",
            email: result.user.email,
            nextPath: safeNextPath(result.next_path),
          });
          return;
        }
        await finishSession(result);
      } catch (err) {
        const message = errorMessage(err, String(err));
        setWakePending(false);
        setState({ kind: "error", message });
      }
    };

    void handleCallback();
  }, [finishSession, navigate, search]);

  const submitLegal = async () => {
    if (state.kind !== "legal" || !legalCheckedAtMs) return;
    setSubmittingLegal(true);
    try {
      const result = await withAuthWakeRetry(async () => {
        try {
          return await finalizeZitadelWebsiteAuth({
            checked_at_ms: legalCheckedAtMs,
            docs: ["tos", "privacy", "license"],
          });
        } catch (error) {
          if (isAuthWakeupError(error)) {
            setWakePending(true);
          }
          throw error;
        }
      });
      if (result.status !== "authenticated") {
        throw new Error("Could not finish sign-in.");
      }
      setWakePending(false);
      await finishSession(result);
    } catch (err) {
      const message = errorMessage(err, String(err));
      setWakePending(false);
      setState({ kind: "error", message });
    } finally {
      setSubmittingLegal(false);
    }
  };

  if (recovery) return recovery;
  return (
    <PageShell
      layout="form"
      title={
        state.kind === "error"
          ? "Could not sign in"
          : state.kind === "working"
            ? "Signing in…"
            : "Sign in"
      }
      description={state.kind === "working" ? "Completing your account sign-in." : undefined}
    >
      {state.kind === "working" ? (
        <div className="border-t pt-6">
          <div className="flex items-center gap-3 text-sm text-muted-foreground" role="status" aria-live="polite">
            <LoadingSpinner size="md" aria-label="Signing in" />
            {wakePending ? AUTH_WAKEUP_MESSAGE : "Finishing sign-in…"}
          </div>
        </div>
      ) : state.kind === "error" ? (
        <div className="border-t pt-6">
          <div className="grid gap-4" role="alert">
            <div className="text-sm text-muted-foreground">
              {shouldHandleAuthWakeupMessage(state.message) ? AUTH_WAKEUP_MESSAGE : state.message}
            </div>
            <Button onClick={() => navigate("/login", { replace: true })}>
              Back to sign in
            </Button>
          </div>
        </div>
      ) : (
        <LegalAcceptancePrompt
          email={state.email}
          checked={legalAccepted}
          disabled={submittingLegal}
          onCheckedChange={(checked) => {
            setLegalAccepted(checked);
            setLegalCheckedAtMs(checked ? Date.now() : null);
          }}
          onSubmit={() => void submitLegal()}
          submitLabel={submittingLegal ? "Finishing sign-in…" : "Continue"}
        />
      )}
    </PageShell>
  );
}
