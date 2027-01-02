import { FormEvent, useEffect, useEffectEvent, useMemo, useRef, useState } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { PageShell } from "@/components/PageShell";
import { LegalAcceptancePrompt } from "@/components/auth/LegalAcceptancePrompt";
import { StepTitle } from "@/components/auth/StepTitle";
import { legalUpdateTitle, type PendingLegalDocument } from "@/lib/legal-history";
import { NewPasswordForm } from "@/components/auth/NewPasswordForm";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { useAuth } from "@/hooks/use-auth";
import {
  completeEmailVerification,
  finalizeZitadelWebsiteAuth,
  resendEmailVerification,
} from "@/lib/auth-api";
import {
  buildLoginPathWithNext,
  navigateToNextPath,
  nextPathRequiresDocumentNavigation,
  safeNextPath,
} from "@/lib/auth-next";
import { useEmailedLink } from "@/hooks/use-emailed-link";
import { useFinishSession } from "@/components/auth/SessionRecovery";
import { errorMessage, isApiError } from "@/lib/api/client";

const linkClassName = "text-primary underline underline-offset-4 hover:text-primary/80";

type VerifyState =
  | { kind: "loading" }
  | { kind: "password" }
  // The link does not say which email it is for, so a new one needs the address.
  | { kind: "new-email" }
  | { kind: "email-sent"; email: string }
  | { kind: "legal"; email: string; documentsChanged?: boolean; pendingDocuments?: PendingLegalDocument[]; nextPath: string }
  | { kind: "done"; formClosed?: boolean };

/** The form that held focus is gone. */
const focusOnMount = (node: HTMLElement | null) => node?.focus();

function BackToSignIn({ nextPath }: { nextPath: string }) {
  return (
    <div className="text-sm text-muted-foreground">
      <Link to={buildLoginPathWithNext(nextPath)} className={linkClassName}>
        Back to sign in
      </Link>
    </div>
  );
}

export default function VerifyEmail() {
  const { status } = useAuth();
  const { finishSession, recovery } = useFinishSession();
  const navigate = useNavigate();
  const location = useLocation();
  const nextPath = useMemo(
    () => safeNextPath(new URLSearchParams(location.search).get("next")),
    [location.search],
  );
  const { userId, code, forgetLink } = useEmailedLink();
  // An existing cookie can belong to a different account. A complete
  // verification link must finish its own exchange before we redirect.
  const linkComplete = Boolean(userId && code);
  const useExistingSession = status === "authenticated" && !linkComplete;

  const [state, setState] = useState<VerifyState>({ kind: linkComplete ? "loading" : "done" });
  const [error, setError] = useState<string | null>(
    linkComplete ? null : "This link is incomplete, or it was already used. Get a new email, or sign in.",
  );
  const [submitting, setSubmitting] = useState(false);
  const [legalAccepted, setLegalAccepted] = useState(false);
  const [legalCheckedAtMs, setLegalCheckedAtMs] = useState<number | null>(null);
  const [email, setEmail] = useState("");
  const exchangeStartedRef = useRef(false);

  const exchangeCode = async (password?: string) => {
    setSubmitting(true);
    setError(null);
    try {
      const result = await completeEmailVerification({
        user_id: userId,
        code,
        next: nextPath,
        ...(password === undefined ? {} : { password }),
      });
      if (result.status === "password_required") {
        setState({ kind: "password" });
        return;
      }
      forgetLink();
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
      setError(errorMessage(err, String(err)));
      // A failed password step keeps its form: the same code can be sent again,
      // unless the link itself does not work.
      const linkInvalid = isApiError(err) && err.code === "verification_link_invalid";
      if (password === undefined || linkInvalid) {
        setState({ kind: "done", formClosed: password !== undefined });
      }
    } finally {
      setSubmitting(false);
    }
  };
  const exchangeCodeOnOpen = useEffectEvent(() => void exchangeCode());

  useEffect(() => {
    if (recovery || !useExistingSession || !nextPathRequiresDocumentNavigation(nextPath)) {
      return;
    }
    navigateToNextPath(navigate, nextPath, { replace: true });
  }, [recovery, navigate, nextPath, useExistingSession]);

  useEffect(() => {
    // The verification code is single-use; guard against StrictMode's
    // double-invoked effects consuming it twice in dev.
    if (exchangeStartedRef.current || !linkComplete) return;
    exchangeStartedRef.current = true;
    exchangeCodeOnOpen();
  }, [linkComplete]);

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

  const sendNewEmail = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      const result = await resendEmailVerification({ email });
      setState({ kind: "email-sent", email: result.user.email });
    } catch (err) {
      setError(errorMessage(err, String(err)));
    } finally {
      setSubmitting(false);
    }
  };

  const newEmail = (
    <p className="text-sm text-muted-foreground">
      Has the link expired?{" "}
      <button
        type="button"
        className={linkClassName}
        autoFocus={state.kind === "done" && state.formClosed}
        disabled={submitting}
        onClick={() => {
          setError(null);
          setState({ kind: "new-email" });
        }}
      >
        Get a new email
      </button>
    </p>
  );

  if (recovery) return recovery;
  if (useExistingSession) {
    if (nextPathRequiresDocumentNavigation(nextPath)) {
      return null;
    }
    return <Navigate to={nextPath} replace />;
  }

  const updateTitle =
    state.kind === "legal" ? legalUpdateTitle(state.documentsChanged, state.pendingDocuments) : null;
  return (
    <PageShell
      title={updateTitle ? <StepTitle>{updateTitle}</StepTitle> : "Verify your email"}
      description={updateTitle ? undefined : "Completing your Pandects email verification."}
      layout="form"
    >
      <div className="grid gap-6">
        {error && state.kind !== "legal" && (
          <Alert variant="destructive">
            <AlertTitle as="h2">
              {state.kind === "new-email" ? "Could not send the email" : "Could not verify email"}
            </AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}
        {state.kind === "legal" ? (
          <LegalAcceptancePrompt
            email={state.email}
            documentsChanged={state.documentsChanged}
            pendingDocuments={state.pendingDocuments}
            checked={legalAccepted}
            submitting={submitting}
            error={error}
            errorAction={<BackToSignIn nextPath={state.nextPath} />}
            onCheckedChange={(checked) => {
              setLegalAccepted(checked);
              setLegalCheckedAtMs(checked ? Date.now() : null);
            }}
            onSubmit={() => void submitLegal()}
          />
        ) : state.kind === "password" ? (
          <div className="grid gap-6 border-t border-border pt-6">
            <div role="status">
              <h2 className="text-base font-medium">Choose a password</h2>
              <p className="mt-1 text-sm text-muted-foreground">
                Pandects could not confirm that this browser made the latest sign-up for this
                email. Set a new password to open the account. Any earlier password stops working.
              </p>
            </div>
            <NewPasswordForm
              onSubmit={(password) => void exchangeCode(password)}
              submitting={submitting}
              submitLabel={submitting ? "Setting password…" : "Set password and continue"}
            />
            <div className="grid gap-3 text-sm text-muted-foreground">
              {newEmail}
              <BackToSignIn nextPath={nextPath} />
            </div>
          </div>
        ) : state.kind === "new-email" ? (
          <div className="grid gap-6 border-t border-border pt-6">
            <h2 className="text-base font-medium">Get a new email</h2>
            <form className="grid gap-5" onSubmit={(event) => void sendNewEmail(event)}>
              <div className="grid gap-2">
                <Label htmlFor="verify-email" className="text-sm/5 font-medium text-foreground/90">
                  Email
                </Label>
                <Input
                  id="verify-email"
                  type="email"
                  autoComplete="email"
                  autoFocus
                  value={email}
                  onChange={(event) => setEmail(event.target.value)}
                  required
                  className="h-11 bg-card"
                />
              </div>
              <div className="pt-1">
                <Button type="submit" disabled={submitting} className="min-w-40 px-6">
                  {submitting ? "Sending email…" : "Send email"}
                </Button>
              </div>
            </form>
            <BackToSignIn nextPath={nextPath} />
          </div>
        ) : state.kind === "email-sent" ? (
          <div className="grid gap-6 border-t border-border pt-6">
            <Alert ref={focusOnMount} tabIndex={-1}>
              <AlertTitle as="h2">Check your email</AlertTitle>
              <AlertDescription>
                If <span className="font-medium">{state.email}</span> still has to be verified, we
                sent a new link. Earlier links may no longer work.
              </AlertDescription>
            </Alert>
            <BackToSignIn nextPath={nextPath} />
          </div>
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
              {error && newEmail}
              <BackToSignIn nextPath={nextPath} />
            </div>
          </div>
        )}
      </div>
    </PageShell>
  );
}
