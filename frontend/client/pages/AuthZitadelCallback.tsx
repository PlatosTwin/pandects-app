import { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { PageShell } from "@/components/PageShell";
import { Button } from "@/components/ui/button";
import { LegalAcceptancePrompt } from "@/components/auth/LegalAcceptancePrompt";
import { StepTitle } from "@/components/auth/StepTitle";
import { legalUpdateTitle, type PendingLegalDocument } from "@/lib/legal-history";
import { LoadingSpinner } from "@/components/ui/loading-spinner";
import { textLinkClass } from "@/components/ui/text-link";
import {
  completeZitadelWebsiteAuth,
  finalizeZitadelWebsiteAuth,
} from "@/lib/auth-api";
import { useFinishSession } from "@/components/auth/SessionRecovery";
import { buildLoginPathWithNext, PROVIDER_NEXT_KEY, safeNextPath } from "@/lib/auth-next";
import {
  AUTH_WAKEUP_MESSAGE,
  isAuthWakeupError,
  prewarmAuthBackend,
  shouldHandleAuthWakeupMessage,
  withAuthWakeRetry,
} from "@/lib/auth-wake";
import { errorMessage, isApiError } from "@/lib/api/client";
import { readSessionStorage } from "@/lib/storage";

const NOT_FINISHED = "Sign-in did not finish. Please try again.";

type CallbackState =
  | { kind: "working" }
  | { kind: "error"; message: string }
  | { kind: "legal"; email: string; documentsChanged?: boolean; pendingDocuments?: PendingLegalDocument[]; nextPath: string };

export default function AuthZitadelCallback() {
  const navigate = useNavigate();
  const { finishSession, finishMcpToken, recovery } = useFinishSession();
  const [state, setState] = useState<CallbackState>({ kind: "working" });
  const [legalAccepted, setLegalAccepted] = useState(false);
  const [legalCheckedAtMs, setLegalCheckedAtMs] = useState<number | null>(null);
  const [submittingLegal, setSubmittingLegal] = useState(false);
  const [legalError, setLegalError] = useState<string | null>(null);
  const [wakePending, setWakePending] = useState(false);
  const exchangeStartedRef = useRef(false);

  useEffect(() => {
    // The OAuth code / intent token is single-use; guard against StrictMode's
    // double-invoked effects consuming it twice in dev.
    if (exchangeStartedRef.current) return;
    exchangeStartedRef.current = true;

    const handleCallback = async () => {
      try {
        const params = new URLSearchParams(window.location.search);
        // After the first await, this history entry could belong to another page.
        window.history.replaceState(window.history.state, document.title, window.location.pathname);
        const oauthError = params.get("error");
        if (oauthError) {
          // Anyone can write a link to this page, so its error_description is not shown.
          throw new Error(oauthError === "access_denied" ? "You canceled the sign-in." : NOT_FINISHED);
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
          throw new Error(NOT_FINISHED);
        }

        await prewarmAuthBackend();
        const result = await withAuthWakeRetry(async () => {
          try {
            return hasIntent
              ? await completeZitadelWebsiteAuth({
                  intent_id: intentId!,
                  intent_token: intentToken!,
                  // The API refuses an intent without the state from the start of this sign-in.
                  ...(callbackState ? { state: callbackState } : {}),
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
          finishMcpToken(result);
          return;
        }
        if (result.status === "legal_required") {
          setState({
            kind: "legal",
            email: result.user.email,
            documentsChanged: result.legal_documents_changed,
            pendingDocuments: result.legal_pending_documents,
            nextPath: safeNextPath(result.next_path),
          });
          return;
        }
        await finishSession(result);
      } catch (err) {
        // The sign-in is too old, or it started in another browser.
        const stale = isApiError(err) && err.code === "auth_failed";
        const message = stale ? NOT_FINISHED : errorMessage(err, String(err));
        setWakePending(false);
        setState({ kind: "error", message });
      }
    };

    void handleCallback();
  }, [finishSession, finishMcpToken]);

  const submitLegal = async () => {
    if (state.kind !== "legal" || !legalCheckedAtMs) return;
    setSubmittingLegal(true);
    setLegalError(null);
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
      // The person can press Continue again without a new sign-in.
      setWakePending(false);
      setLegalError(errorMessage(err, String(err)));
    } finally {
      setSubmittingLegal(false);
    }
  };

  const updateTitle =
    state.kind === "legal" ? legalUpdateTitle(state.documentsChanged, state.pendingDocuments) : null;
  if (recovery) return recovery;
  return (
    <PageShell
      layout="form"
      title={
        state.kind === "error"
          ? "Could not sign in"
          : state.kind === "working"
            ? "Signing in…"
            : updateTitle ? <StepTitle>{updateTitle}</StepTitle> : "Sign in"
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
            <Button
              onClick={() =>
                navigate(buildLoginPathWithNext(readSessionStorage(PROVIDER_NEXT_KEY)), { replace: true })
              }
            >
              Back to sign in
            </Button>
          </div>
        </div>
      ) : (
        <LegalAcceptancePrompt
          email={state.email}
          documentsChanged={state.documentsChanged}
          pendingDocuments={state.pendingDocuments}
          checked={legalAccepted}
          submitting={submittingLegal}
          error={legalError && shouldHandleAuthWakeupMessage(legalError) ? AUTH_WAKEUP_MESSAGE : legalError}
          errorAction={
            <Link
              to={buildLoginPathWithNext(state.nextPath)}
              replace
              className={textLinkClass}
            >
              Back to sign in
            </Link>
          }
          onCheckedChange={(checked) => {
            setLegalAccepted(checked);
            setLegalCheckedAtMs(checked ? Date.now() : null);
          }}
          onSubmit={() => void submitLegal()}
        />
      )}
    </PageShell>
  );
}
