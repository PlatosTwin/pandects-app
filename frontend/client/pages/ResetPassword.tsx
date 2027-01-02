import { FormEvent, useEffect, useMemo, useState } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { PageShell } from "@/components/PageShell";
import { TurnstileWidget } from "@/components/auth/TurnstileWidget";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { textLinkClass } from "@/components/ui/text-link";
import { useAuth } from "@/hooks/use-auth";
import { requestPasswordReset } from "@/lib/auth-api";
import { navigateToNextPath, nextPathRequiresDocumentNavigation, safeNextPath } from "@/lib/auth-next";
import { useCaptcha } from "@/hooks/use-captcha";
import { errorMessage } from "@/lib/api/client";
import { rememberResetReturn } from "@/lib/reset-return";

export default function ResetPassword() {
  const { status } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const nextPath = useMemo(
    () => safeNextPath(new URLSearchParams(location.search).get("next")),
    [location.search],
  );
  const [email, setEmail] = useState(() => new URLSearchParams(location.search).get("email") ?? "");
  const [submitting, setSubmitting] = useState(false);
  const [submittedEmail, setSubmittedEmail] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const captcha = useCaptcha(status !== "authenticated");

  useEffect(() => {
    if (status !== "authenticated" || !nextPathRequiresDocumentNavigation(nextPath)) {
      return;
    }
    navigateToNextPath(navigate, nextPath, { replace: true });
  }, [navigate, nextPath, status]);

  if (status === "authenticated") {
    if (nextPathRequiresDocumentNavigation(nextPath)) {
      return null;
    }
    return <Navigate to={nextPath} replace />;
  }

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (submitting || captcha.pending) return;
    setSubmitting(true);
    setError(null);
    try {
      await requestPasswordReset({ email, captcha_token: captcha.token });
      rememberResetReturn(nextPath);
      setSubmittedEmail(email);
    } catch (err) {
      setError(errorMessage(err, String(err)));
    } finally {
      captcha.reset();
      setSubmitting(false);
    }
  };

  return (
    <PageShell
      title="Reset password"
      description="Request a Pandects password reset link for your email address."
      layout="form"
    >
      <div className="w-full border-t border-border pt-6">
        <div className="grid gap-6">
          {submittedEmail ? (
            <Alert>
              <AlertTitle as="h2">Check your email</AlertTitle>
              <AlertDescription>
                If an account exists for <span className="font-medium">{submittedEmail}</span>, we sent a password reset link.
              </AlertDescription>
            </Alert>
          ) : null}

          {error ? (
            <Alert variant="destructive">
              <AlertTitle as="h2">Could not request reset</AlertTitle>
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          ) : null}

          <form className="grid gap-5" onSubmit={submit}>
            <div className="grid gap-2">
              <Label htmlFor="reset-email" className="text-sm/5 font-medium text-foreground/90">
                Email
              </Label>
              <Input
                id="reset-email"
                type="email"
                autoComplete="email"
                value={email}
                onChange={(event) => setEmail(event.target.value)}
                required
                className="h-11 bg-card"
              />
            </div>
            <TurnstileWidget {...captcha.field} />
            <div className="pt-1">
              <Button
                type="submit"
                disabled={submitting || captcha.pending}
                className="min-w-40 px-6"
              >
                {submitting ? "Sending reset link…" : "Send reset link"}
              </Button>
            </div>
          </form>

          <div className="text-sm text-muted-foreground">
            Remembered it?{" "}
            <Link
              to={`/login?next=${encodeURIComponent(nextPath)}`}
              className={textLinkClass}
            >
              Back to sign in
            </Link>
            .
          </div>
        </div>
      </div>
    </PageShell>
  );
}
