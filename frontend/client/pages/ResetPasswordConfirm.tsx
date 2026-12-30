import { useMemo, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { PageShell } from "@/components/PageShell";
import { NewPasswordForm } from "@/components/auth/NewPasswordForm";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { useAuth } from "@/hooks/use-auth";
import { confirmPasswordReset } from "@/lib/auth-api";
import { errorMessage, isApiError } from "@/lib/api/client";

const linkClassName = "text-primary underline underline-offset-4 hover:text-primary/80";

type ResetState =
  | { kind: "form" }
  // The password changed, but the sign-out failed. `password` repeats the request.
  | { kind: "sign-out-failed"; password: string }
  | { kind: "done" };

export default function ResetPasswordConfirm() {
  const { status, retrySession } = useAuth();
  const location = useLocation();
  const params = useMemo(() => new URLSearchParams(location.search), [location.search]);
  const userId = params.get("user_id") ?? params.get("userID") ?? "";
  const code = params.get("code") ?? "";
  const linkComplete = Boolean(userId && code);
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
                The reset link is missing required information. Request a new password reset email.
              </AlertDescription>
            </Alert>
          ) : null}

          {state.kind === "done" ? (
            <Alert>
              <AlertTitle as="h2">Password updated</AlertTitle>
              <AlertDescription className="grid gap-2">
                <p>
                  Every browser that used this account is signed out. Sign in with the new password.
                </p>
                <p>
                  MCP apps are disconnected and must connect again. An app in use can keep access
                  for a few minutes.
                </p>
                <p>
                  API keys still work. Review them on your{" "}
                  <Link to="/account" className={linkClassName}>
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
                  ? "Could not finish signing out"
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
              <Button disabled={submitting} onClick={() => void submit(state.password, true)}>
                {submitting ? "Signing out…" : "Try again"}
              </Button>
            </div>
          ) : null}

          <div className="text-sm text-muted-foreground">
            <Link to="/login" className={linkClassName}>
              Back to sign in
            </Link>
          </div>
        </div>
      </div>
    </PageShell>
  );
}
