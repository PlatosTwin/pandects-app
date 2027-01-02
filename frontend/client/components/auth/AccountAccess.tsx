import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { useMutation, useQuery } from "@tanstack/react-query";
import { TurnstileWidget } from "@/components/auth/TurnstileWidget";
import { useCaptcha } from "@/hooks/use-captcha";
import { PageShell } from "@/components/PageShell";
import { cn } from "@/lib/utils";
import { eyebrowClassName } from "@/components/ui/eyebrow";
import { LegalAcceptancePrompt } from "@/components/auth/LegalAcceptancePrompt";
import { StepTitle } from "@/components/auth/StepTitle";
import { legalUpdateTitle, type PendingLegalDocument } from "@/lib/legal-history";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { FocusableButton } from "@/components/ui/focusable-button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { LoadingSpinner } from "@/components/ui/loading-spinner";
import { useAuth } from "@/hooks/use-auth";
import {
  signupWithPassword,
  fetchPendingLegalDocuments,
  finalizeZitadelWebsiteAuth,
  loginWithPassword,
  resendEmailVerification,
  startZitadelGoogleWebsiteAuth,
} from "@/lib/auth-api";
import {
  navigateToNextPath,
  nextPathHref,
  nextPathRequiresDocumentNavigation,
  PROVIDER_NEXT_KEY,
  safeNextPath,
} from "@/lib/auth-next";
import { useFinishSession } from "@/components/auth/SessionRecovery";
import { prewarmAuthBackend, withAuthWakeRetry } from "@/lib/auth-wake";
import { errorMessage, isApiError } from "@/lib/api/client";
import { writeSessionStorage } from "@/lib/storage";

type AuthState =
  | { kind: "form"; termsExpired?: boolean }
  | { kind: "legal"; email: string; documentsChanged?: boolean; pendingDocuments?: PendingLegalDocument[] }
  | { kind: "verify"; email: string };

const linkClassName = "text-primary underline underline-offset-4 hover:text-primary/80";

function GoogleMark() {
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" className="h-5 w-5">
      <path
        d="M21.805 12.23c0-.68-.061-1.334-.174-1.963H12v3.713h5.498a4.703 4.703 0 0 1-2.04 3.086v2.564h3.3c1.93-1.777 3.047-4.4 3.047-7.4Z"
        fill="#4285F4"
      />
      <path
        d="M12 22c2.76 0 5.076-.915 6.768-2.47l-3.3-2.563c-.916.614-2.09.977-3.468.977-2.656 0-4.906-1.793-5.711-4.205H2.877v2.646A10.22 10.22 0 0 0 12 22Z"
        fill="#34A853"
      />
      <path
        d="M6.289 13.739A6.145 6.145 0 0 1 5.97 11.8c0-.674.116-1.328.319-1.939V7.215H2.877A10.197 10.197 0 0 0 1.8 11.8c0 1.627.389 3.168 1.077 4.585l3.412-2.646Z"
        fill="#FBBC05"
      />
      <path
        d="M12 5.656c1.5 0 2.847.517 3.908 1.534l2.93-2.93C17.07 2.614 14.754 1.6 12 1.6a10.22 10.22 0 0 0-9.123 5.615L6.29 9.86c.805-2.411 3.055-4.204 5.711-4.204Z"
        fill="#EA4335"
      />
    </svg>
  );
}

export function AccountAccess({ signup }: { signup: boolean }) {
  // Returning to /login after a declined session starts a fresh form.
  const location = useLocation();
  return <AccessForm key={location.key} signup={signup} />;
}

function AccessForm({ signup }: { signup: boolean }) {
  const { status, user } = useAuth();
  const { finishSession, openProvider, recovery } = useFinishSession();
  const navigate = useNavigate();
  const location = useLocation();
  const nextPath = useMemo(
    () => safeNextPath(new URLSearchParams(location.search).get("next")),
    [location.search],
  );
  const initialEmail = useMemo(
    () => new URLSearchParams(location.search).get("email") ?? "",
    [location.search],
  );
  // The OAuth authorize route sends a signed-in person here with `terms` when
  // the account has not accepted the current legal documents. Going back to
  // `next` first would only return here.
  const termsRequired = useMemo(
    () => new URLSearchParams(location.search).get("terms") === "required",
    [location.search],
  );
  const [state, setState] = useState<AuthState>({ kind: "form" });
  const [email, setEmail] = useState(initialEmail);
  const [password, setPassword] = useState("");
  const [firstName, setFirstName] = useState("");
  const [lastName, setLastName] = useState("");
  const captcha = useCaptcha(signup && !recovery && state.kind === "form" && status !== "authenticated");
  // Bind the values at submit without putting passwords in serializable
  // mutation variables. A failed request must never replay on reconnect.
  const { mutateAsync: register, reset: clearRegistration } = useMutation({
    mutationFn: (send: () => ReturnType<typeof signupWithPassword>) => send(),
    networkMode: "always",
    retry: false,
    gcTime: 0,
  });
  const [submitting, setSubmitting] = useState(false);
  const [googleSubmitting, setGoogleSubmitting] = useState(false);
  const [resending, setResending] = useState(false);
  const [resendCooldown, setResendCooldown] = useState(false);
  const resendCooldownTimerRef = useRef<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [legalAccepted, setLegalAccepted] = useState(false);
  const [legalCheckedAtMs, setLegalCheckedAtMs] = useState<number | null>(null);
  const canResendVerification =
    !signup && Boolean(email) &&
    error !== null &&
    error.toLowerCase().includes("verify your email before signing in");

  useEffect(() => {
    void prewarmAuthBackend();
    return () => {
      if (resendCooldownTimerRef.current !== null) {
        window.clearTimeout(resendCooldownTimerRef.current);
      }
    };
  }, []);

  const signedInTerms =
    termsRequired && status === "authenticated" && user !== null && state.kind === "form";
  const pendingTerms = useQuery({
    queryKey: ["legal-pending", user?.id],
    queryFn: () => fetchPendingLegalDocuments(),
    enabled: signedInTerms,
    // Offline, a paused request would keep the page on "Checking your session".
    networkMode: "always",
    gcTime: 0,
    retry: false,
  });
  const legal =
    state.kind === "legal"
      ? state
      : signedInTerms && !pendingTerms.isPending
        ? {
            email: user.email,
            documentsChanged: true,
            pendingDocuments: pendingTerms.data?.documents,
          }
        : null;
  // The terms were accepted in another tab, or the person came back to this address.
  const termsAccepted = signedInTerms && pendingTerms.data?.documents.length === 0;
  const useExistingSession = status === "authenticated" && !submitting &&
    (!termsRequired || termsAccepted) &&
    (state.kind === "form" || state.email === user?.email);
  useEffect(() => {
    if (recovery || !useExistingSession || !nextPathRequiresDocumentNavigation(nextPath)) {
      return;
    }
    navigateToNextPath(navigate, nextPath, { replace: true });
  }, [navigate, nextPath, recovery, useExistingSession]);

  if (recovery) return recovery;
  if (useExistingSession) {
    if (nextPathRequiresDocumentNavigation(nextPath)) {
      return null;
    }
    return <Navigate to={nextPath} replace />;
  }

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (captcha.pending || submitting || googleSubmitting) return;
    setSubmitting(true);
    setError(null);
    try {
      const result = signup
        ? await register(() => signupWithPassword({
            email,
            password,
            first_name: firstName.trim() || undefined,
            last_name: lastName.trim() || undefined,
            next: nextPath,
            captcha_token: captcha.token,
          }))
        : await loginWithPassword({ email, password, next: nextPath });
      setPassword("");
      if (result.status === "legal_required") {
        setState({
          kind: "legal",
          email: result.user.email,
          documentsChanged: result.legal_documents_changed,
          pendingDocuments: result.legal_pending_documents,
        });
        return;
      }
      if (result.status === "verification_required") {
        setState({
          kind: "verify",
          email: result.user.email,
        });
        return;
      }
      await finishSession(result);
    } catch (err) {
      if (signup) captcha.reset();
      setError(errorMessage(err, String(err)));
    } finally {
      if (signup) clearRegistration();
      setSubmitting(false);
    }
  };

  const startGoogle = async () => {
    setGoogleSubmitting(true);
    setError(null);
    try {
      const { authorize_url } = await withAuthWakeRetry(() =>
        startZitadelGoogleWebsiteAuth(nextPath),
      );
      writeSessionStorage(PROVIDER_NEXT_KEY, nextPath);
      openProvider(authorize_url);
    } catch (err) {
      setGoogleSubmitting(false);
      setError(errorMessage(err, String(err)));
    }
  };

  const submitLegal = async () => {
    if (!legal || !legalCheckedAtMs) return;
    setSubmitting(true);
    setError(null);
    try {
      const result = await finalizeZitadelWebsiteAuth({
        checked_at_ms: legalCheckedAtMs,
        docs: ["tos", "privacy", "license"],
      });
      if (result.status === "verification_required") {
        setState({
          kind: "verify",
          email: legal.email,
        });
        return;
      }
      await finishSession(result);
    } catch (err) {
      const expired = isApiError(err) && err.code === "terms_prompt_expired";
      if (expired && signedInTerms) {
        setError("This page expired.");
      } else if (expired) {
        setLegalAccepted(false);
        setLegalCheckedAtMs(null);
        setState({ kind: "form", termsExpired: true });
        setError(`This page expired. Please ${signup ? "create your account" : "sign in"} again.`);
      } else {
        setError(errorMessage(err, String(err)));
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleResendVerification = async (targetEmail: string) => {
    if (!targetEmail) return;
    setResending(true);
    setError(null);
    try {
      const result = await resendEmailVerification({ email: targetEmail });
      setState({
        kind: "verify",
        email: result.user.email,
      });
      setResendCooldown(true);
      if (resendCooldownTimerRef.current !== null) {
        window.clearTimeout(resendCooldownTimerRef.current);
      }
      resendCooldownTimerRef.current = window.setTimeout(() => {
        setResendCooldown(false);
      }, 30_000);
    } catch (err) {
      setError(errorMessage(err, String(err)));
      // The step keeps the button, so the person can try again.
      setState({ kind: "verify", email: targetEmail });
    } finally {
      setResending(false);
    }
  };

  if (
    !submitting &&
    state.kind === "form" &&
    ((termsRequired && status === "loading") || (signedInTerms && pendingTerms.isPending))
  ) {
    return (
      <PageShell title="Sign in" layout="form">
        <p role="status" className="border-t border-border pt-6 text-sm text-muted-foreground">
          Checking your session…
        </p>
      </PageShell>
    );
  }

  const mode = signup ? "signup" : "login";
  const accountQuery = state.kind === "verify"
    ? `email=${encodeURIComponent(state.email)}&next=${encodeURIComponent(nextPath)}`
    : "";
  const updateTitle = legal ? legalUpdateTitle(legal.documentsChanged, legal.pendingDocuments) : null;
  return (
    <PageShell
      title={updateTitle ? <StepTitle>{updateTitle}</StepTitle> : signup ? "Create account" : "Sign in"}
      description={
        !signup && !legal && status === "anonymous"
          ? "Sign in to Pandects to manage API keys, review usage, and unlock full access."
          : undefined
      }
      layout="form"
    >
      <div className="grid gap-6">
        {error && !legal ? (
          <Alert variant="destructive">
            <AlertTitle as="h2">
              {state.kind === "verify"
                ? "Could not send the email"
                : signup ? "Could not create account" : "Could not sign in"}
            </AlertTitle>
            <AlertDescription>
              <div className="grid gap-3">
                <div>{error}</div>
                {canResendVerification ? (
                  <div>
                    <Button
                      type="button"
                      variant="link"
                      className="h-auto p-0 text-primary"
                      onClick={() => void handleResendVerification(email)}
                      disabled={resending}
                    >
                      {resending ? "Resending verification email…" : "Resend verification email"}
                    </Button>
                  </div>
                ) : null}
              </div>
            </AlertDescription>
          </Alert>
        ) : null}
        {legal ? (
          <LegalAcceptancePrompt
            email={legal.email}
            documentsChanged={legal.documentsChanged}
            pendingDocuments={legal.pendingDocuments}
            checked={legalAccepted}
            submitting={submitting}
            error={error}
            errorAction={
              signedInTerms ? (
                // The address that asked for the terms gives this browser a new prompt.
                <a href={nextPathHref(nextPath)} className="text-primary underline underline-offset-4">
                  Open the terms again
                </a>
              ) : null
            }
            onCheckedChange={(checked) => {
              setLegalAccepted(checked);
              setLegalCheckedAtMs(checked ? Date.now() : null);
            }}
            onSubmit={() => void submitLegal()}
          />
        ) : state.kind === "verify" ? (
          <div className="w-full border-t border-border pt-6">
            <div className="grid gap-4">
              <div>
                <h2 className="text-base font-medium">
                  <StepTitle>Check your email</StepTitle>
                </h2>
                {/* The server gives a new and an existing account the same answer. The owner of
                    an account that is already verified gets an email that says so. Do not say
                    more here. */}
                <p className="mt-1 text-sm text-muted-foreground">
                  A new account for{" "}
                  <span className="font-medium text-foreground">{state.email}</span> gets an email
                  with a link. Open the link to verify your address.
                </p>
              </div>
              <div>
                <Button
                  type="button"
                  variant="outline"
                  onClick={() => void handleResendVerification(state.email)}
                  disabled={resending || resendCooldown}
                >
                  {resending
                    ? "Requesting…"
                    : resendCooldown
                      ? "New email requested"
                      : "Request a new email"}
                </Button>
              </div>
              <p className="text-sm text-muted-foreground">
                Already have an account?{" "}
                <Link replace to={`/login?${accountQuery}`} className={linkClassName}>
                  Sign in
                </Link>{" "}
                or{" "}
                <Link to={`/reset-password?${accountQuery}`} className={linkClassName}>
                  reset your password
                </Link>
                .
              </p>
            </div>
          </div>
        ) : (
          <div className="w-full border-t border-border pt-6">
            <div className="grid grid-cols-1 gap-5">
              <div className="grid grid-cols-1 gap-6">
                <div>
                  <Button
                    onClick={() => void startGoogle()}
                    disabled={submitting || googleSubmitting}
                    variant="outline"
                    className="h-auto min-h-11 w-full whitespace-normal px-5 shadow-raised"
                  >
                    <GoogleMark />
                    {googleSubmitting ? "Redirecting…" : "Continue with Google"}
                  </Button>
                </div>
                <div className={cn("flex items-center gap-4", eyebrowClassName)}>
                  <div className="flex-1 border-t border-border" aria-hidden="true" />
                  <span className="text-center">{signup ? "or sign up with email" : "or sign in with email"}</span>
                  <div className="flex-1 border-t border-border" aria-hidden="true" />
                </div>
              </div>
              <form className="grid gap-5" onSubmit={submit}>
                {signup && (
                  <div className="grid gap-4 sm:grid-cols-2">
                    <div className="grid gap-2">
                      <Label htmlFor="signup-first-name">First name (optional)</Label>
                      <Input
                        id="signup-first-name"
                        autoComplete="given-name"
                        value={firstName}
                        onChange={(event) => setFirstName(event.target.value)}
                        className="h-11 bg-card"
                      />
                    </div>
                    <div className="grid gap-2">
                      <Label htmlFor="signup-last-name">Last name (optional)</Label>
                      <Input
                        id="signup-last-name"
                        autoComplete="family-name"
                        value={lastName}
                        onChange={(event) => setLastName(event.target.value)}
                        className="h-11 bg-card"
                      />
                    </div>
                  </div>
                )}
                <div className="grid gap-2">
                  <Label htmlFor={`${mode}-email`} className="text-sm/5 font-medium text-foreground/90">
                    Email
                  </Label>
                  <Input
                    id={`${mode}-email`}
                    type="email"
                    autoComplete="email"
                    value={email}
                    onChange={(event) => setEmail(event.target.value)}
                    required
                    className="h-11 bg-card"
                  />
                </div>
                <div className="grid gap-2">
                  <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
                    <Label
                      htmlFor={`${mode}-password`}
                      className="text-sm/5 font-medium text-foreground/90"
                    >
                      Password
                    </Label>
                    {!signup && (
                      <Link
                        to={`/reset-password?next=${encodeURIComponent(nextPath)}`}
                        className="text-sm font-medium text-primary/90 hover:text-primary hover:underline"
                      >
                        Forgot password?
                      </Link>
                    )}
                  </div>
                  <Input
                    id={`${mode}-password`}
                    type="password"
                    autoComplete={signup ? "new-password" : "current-password"}
                    minLength={signup ? 8 : undefined}
                    aria-describedby={signup ? "signup-password-help" : undefined}
                    value={password}
                    onChange={(event) => setPassword(event.target.value)}
                    autoFocus={state.kind === "form" && state.termsExpired}
                    required
                    className="h-11 bg-card"
                  />
                </div>
                {signup && (
                  <p id="signup-password-help" className="text-sm text-muted-foreground">
                    Use 8 to 128 characters. Next, accept the terms and verify your email.
                  </p>
                )}
                {signup && <TurnstileWidget {...captcha.field} />}
                <div className="pt-1">
                  <FocusableButton
                    type="submit"
                    disabled={googleSubmitting || captcha.pending}
                    inactive={submitting}
                    className="h-11 w-full"
                  >
                    {submitting ? (
                      <span className="inline-flex items-center gap-2">
                        <LoadingSpinner size="sm" aria-label={signup ? "Creating account" : "Signing in"} />
                        {signup ? "Creating account…" : "Signing in…"}
                      </span>
                    ) : signup ? "Create account" : "Sign in"}
                  </FocusableButton>
                </div>
              </form>

              <div className="text-sm text-muted-foreground">
                {signup ? "Already have an account?" : "New to Pandects?"}{" "}
                <Link
                  to={`/${signup ? "login" : "signup"}?next=${encodeURIComponent(nextPath)}`}
                  className="font-medium text-primary underline underline-offset-4 hover:text-primary/80"
                >
                  {signup ? "Sign in" : "Create account"}
                </Link>
              </div>
            </div>
          </div>
        )}
      </div>
    </PageShell>
  );
}
