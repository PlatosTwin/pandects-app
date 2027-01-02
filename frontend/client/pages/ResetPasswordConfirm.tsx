import { useState } from "react";
import { Link } from "react-router-dom";
import { PageShell } from "@/components/PageShell";
import { NewPasswordForm } from "@/components/auth/NewPasswordForm";
import { StepTitle } from "@/components/auth/StepTitle";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { FocusableButton } from "@/components/ui/focusable-button";
import { textLinkClass } from "@/components/ui/text-link";
import { useAuth } from "@/hooks/use-auth";
import { useEmailedLink } from "@/hooks/use-emailed-link";
import { confirmPasswordReset } from "@/lib/auth-api";
import { buildLoginPathWithNext } from "@/lib/auth-next";
import { errorMessage, isApiError } from "@/lib/api/client";
import { forgetResetReturn, resetReturn } from "@/lib/reset-return";

type ResetState =
  | { kind: "form" }
  // The password changed, but a later step failed. `password` repeats the request.
  | { kind: "sign-out-failed"; password: string }
  | { kind: "done" };

export default function ResetPasswordConfirm() {
  const { status, retrySession } = useAuth();
  const { userId, code, forgetLink } = useEmailedLink();
  const linkComplete = Boolean(userId && code);
  const [nextPath] = useState(resetReturn);
  const [state, setState] = useState<ResetState>({ kind: "form" });
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (password: string, signOutOnly = false) => {
    setSubmitting(true);
    setError(null);
    try {
      await confirmPasswordReset({
        user_id: userId,
        code,
        password,
        ...(signOutOnly ? { sign_out_only: true } : {}),
      });
      forgetLink();
      forgetResetReturn();
      setState({ kind: "done" });
      // The reset can have ended this browser's own session.
      if (status === "authenticated") void retrySession();
    } catch (err) {
      setError(errorMessage(err, String(err)));
      if (isApiError(err) && err.code === "sign_out_incomplete") {
        setState({ kind: "sign-out-failed", password });
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <PageShell
      title="Choose a new password"
      description="Finish resetting your Pandects password."
      layout="form"
    >
      <div className="w-full border-t border-border pt-6">
        <div className="grid gap-6">
          {!linkComplete ? (
            <Alert variant="destructive">
              <AlertTitle as="h2">Invalid reset link</AlertTitle>
              <AlertDescription>
                The reset link is incomplete, or it was already used.{" "}
                <Link to={`/reset-password?next=${encodeURIComponent(nextPath)}`} className={textLinkClass}>
                  Request a new password reset email
                </Link>
                .
              </AlertDescription>
            </Alert>
          ) : null}

          {state.kind === "done" ? (
            <Alert role={undefined}>
              <AlertTitle as="h2">
                <StepTitle>Password updated</StepTitle>
              </AlertTitle>
              <AlertDescription role="alert" className="grid gap-2">
                <p>
                  Every browser that used this account is signed out. Sign in with the new password.
                </p>
                <p>
                  MCP apps are disconnected and must connect again. An app in use can keep access
                  for a few minutes.
                </p>
                <p>
                  API keys still work. Review them on your{" "}
                  <Link to="/account" className={textLinkClass}>
                    account page
                  </Link>
                  .
                </p>
              </AlertDescription>
            </Alert>
          ) : null}

          {error ? (
            <Alert variant="destructive">
              <AlertTitle as="h2">
                {state.kind === "sign-out-failed"
                  ? "Could not finish the reset"
                  : "Could not reset password"}
              </AlertTitle>
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          ) : null}

          {state.kind === "form" ? (
            <NewPasswordForm
              onSubmit={(password) => void submit(password)}
              submitting={submitting}
              disabled={!linkComplete}
              submitLabel={submitting ? "Updating password…" : "Update password"}
            />
          ) : null}

          {state.kind === "sign-out-failed" ? (
            <div>
              <FocusableButton
                autoFocus
                inactive={submitting}
                onClick={() => void submit(state.password, true)}
              >
                {submitting ? "Finishing…" : "Try again"}
              </FocusableButton>
            </div>
          ) : null}

          <div className="text-sm text-muted-foreground">
            <Link to={buildLoginPathWithNext(nextPath)} className={textLinkClass}>
              Back to sign in
            </Link>
          </div>
        </div>
      </div>
    </PageShell>
  );
}
