// @vitest-environment jsdom
import { onlineManager, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { BrowserRouter, Link, MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { ProtectedRoute } from "@/components/auth/ProtectedRoute";
import { AuthContext, AuthProvider } from "@/contexts/AuthContext";
import { useAuth } from "@/hooks/use-auth";
import { ApiError } from "@/lib/api/client";
import * as authNext from "@/lib/auth-next";
import { prewarmAuthBackend } from "@/lib/auth-wake";
import { LEGAL_HISTORY } from "@/lib/legal-history";
import AuthZitadelCallback from "./AuthZitadelCallback";
import Login from "./Login";
import ResetPassword from "./ResetPassword";
import ResetPasswordConfirm from "./ResetPasswordConfirm";
import Signup from "./Signup";
import VerifyEmail from "./VerifyEmail";

const api = vi.hoisted(() => ({
  completeEmailVerification: vi.fn(),
  completeZitadelWebsiteAuth: vi.fn(),
  fetchMe: vi.fn(),
  fetchCaptchaSiteKey: vi.fn(),
  requestPasswordReset: vi.fn(),
  confirmPasswordReset: vi.fn(),
  signupWithPassword: vi.fn(),
  finalizeZitadelWebsiteAuth: vi.fn(),
  fetchPendingLegalDocuments: vi.fn(),
  startZitadelGoogleWebsiteAuth: vi.fn(),
  loginWithPassword: vi.fn(),
  resendEmailVerification: vi.fn(),
}));
vi.mock("@/lib/auth-api", () => api);
vi.mock("@/lib/session-api", () => api);
vi.mock("@/lib/auth-wake", () => ({
  prewarmAuthBackend: vi.fn(),
  isAuthWakeupError: () => false,
  shouldHandleAuthWakeupMessage: () => false,
  withAuthWakeRetry: (run: () => unknown) => run(),
}));

const email = "visitor@example.com";
const password = "test-password";
const user = { id: "u1", email };
const privacyVersion = LEGAL_HISTORY.privacy.versions.at(-1)!.version;
const refresh = vi.fn(async () => undefined);

function ReturnLocation() {
  const { pathname, search, hash } = useLocation();
  return <output>{pathname}{search}{hash}</output>;
}

function renderPage(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <AuthContext.Provider value={{
        status: "anonymous", user: null, session_token: null, wakePending: false,
        refresh, retrySession: async () => undefined, logout: vi.fn(),
      }}>
        <MemoryRouter initialEntries={[path]}>
          <Routes>
            <Route path="/signup" element={<Signup />} />
            <Route path="/verify-email" element={<VerifyEmail />} />
            <Route path="/auth/zitadel/callback" element={<AuthZitadelCallback />} />
            <Route path="/account" element={<div>Account overview</div>} />
            <Route path="/reset-password" element={<ResetPassword />} />
            <Route path="/reset-password/confirm" element={<ResetPasswordConfirm />} />
            <Route path="/login" element={<Login />} />
            <Route path="/favorites" element={<div>My favorites</div>} />
            <Route path="/search" element={<ReturnLocation />} />
            <Route path="/agreements/:agreementUuid" element={<ReturnLocation />} />
            <Route path="/agreements/:agreementUuid/transaction-structure" element={<ReturnLocation />} />
          </Routes>
        </MemoryRouter>
      </AuthContext.Provider>
    </QueryClientProvider>,
  );
}

afterEach(() => {
  cleanup();
  window.history.replaceState(null, "", "/");
  window.sessionStorage.clear();
  window.localStorage.clear();
  document.querySelector('script[data-turnstile="true"]')?.remove();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  vi.resetAllMocks();
});

function fillCredentials() {
  fireEvent.change(screen.getByLabelText("Email"), { target: { value: email } });
  fireEvent.change(screen.getByLabelText("Password"), { target: { value: password } });
}

it("reaches the protected destination after a dropped session response without resubmitting credentials", async () => {
  api.fetchMe
    .mockRejectedValueOnce(new ApiError({ status: 401, message: "Sign in required." }))
    .mockRejectedValueOnce(new TypeError("Connection dropped"))
    .mockResolvedValueOnce({ user });
  api.loginWithPassword.mockResolvedValue({ status: "authenticated", next_path: "/favorites", user });
  render(
    <QueryClientProvider client={new QueryClient()}>
      <AuthProvider>
        <MemoryRouter initialEntries={["/login?next=%2Faccount"]}>
          <Routes>
            <Route path="/login" element={<Login />} />
            <Route path="/favorites" element={<ProtectedRoute>My favorites</ProtectedRoute>} />
            <Route path="/account" element={<div>Wrong destination</div>} />
          </Routes>
        </MemoryRouter>
      </AuthProvider>
    </QueryClientProvider>,
  );
  await screen.findByText(/Sign in to Pandects to manage/);
  fillCredentials();
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
  fireEvent.click(await screen.findByRole("button", { name: "Retry session check" }));
  expect(await screen.findByText("My favorites")).toBeTruthy();
  expect(api.loginWithPassword).toHaveBeenCalledOnce();
  expect(api.fetchMe).toHaveBeenCalledTimes(3);
});

function SessionIdentity() {
  const { status, user } = useAuth();
  return <p>{user?.email ?? status}</p>;
}

it.each(["verify", "leave login", "leave verification"])(
  "refreshes the cookie owner without overriding navigation during %s",
  async (flow) => {
    const verifying = flow !== "leave login";
    const initial = verifying ? "/verify-email?user_id=u1&code=once" : "/login";
    if (verifying) api.fetchMe.mockResolvedValueOnce({ user: { id: "previous", email: "old@example.com" } });
    else api.fetchMe.mockRejectedValueOnce(new ApiError({ status: 401, message: "Sign in" }));
    api.fetchMe.mockResolvedValueOnce({ user });
    let complete!: () => void;
    const action = verifying ? api.completeEmailVerification : api.loginWithPassword;
    action.mockReturnValueOnce(new Promise(resolve => {
      complete = () => resolve({ status: "authenticated", next_path: "/favorites", user });
    }));
    render(
      <QueryClientProvider client={new QueryClient()}>
        <AuthProvider>
          <MemoryRouter initialEntries={[initial]}>
            <SessionIdentity />
            <Link to="/search">Leave</Link>
            <Routes>
              <Route path="/login" element={<Login />} />
              <Route path="/verify-email" element={<VerifyEmail />} />
              <Route path="*" element={<ReturnLocation />} />
            </Routes>
          </MemoryRouter>
        </AuthProvider>
      </QueryClientProvider>,
    );
    await screen.findByText(verifying ? "old@example.com" : "anonymous");
    if (!verifying) {
      fillCredentials();
      fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    }
    expect(action).toHaveBeenCalledOnce();
    if (flow !== "verify") fireEvent.click(screen.getByText("Leave"));
    else expect(screen.queryByText("/account")).toBeNull();
    await act(async () => complete());
    expect(api.fetchMe).toHaveBeenCalledTimes(2);
    expect(screen.getByText(email)).toBeTruthy();
    expect(screen.getByText(flow === "verify" ? "/favorites" : "/search")).toBeTruthy();
  },
);

it.each(["health check", "token exchange", "stay"])(
  "keeps the active history entry intact during the Google callback (%s)",
  async (phase) => {
    const destination = "/search?year=2021&q=merger#search-results";
    const callback = "/auth/zitadel/callback";
    window.history.replaceState({ idx: 4, key: "auth" }, "", callback + "?code=once&state=state");
    let resume!: () => void;
    const gate = new Promise<void>((resolve) => { resume = resolve; });
    if (phase === "health check") vi.mocked(prewarmAuthBackend).mockReturnValueOnce(gate);
    api.fetchMe.mockRejectedValue(new ApiError({ status: 401, message: "Sign in" }));
    api.completeZitadelWebsiteAuth.mockImplementation(async () => {
      if (phase === "health check") return { status: "authenticated", next_path: "/account", user };
      await gate;
      return { status: "mcp_token", next_path: "/account", access_token: "fixture" };
    });
    render(
      <QueryClientProvider client={new QueryClient()}>
        <AuthProvider>
          <BrowserRouter>
            <Link to={destination} state={{ source: "search" }}>Leave sign-in</Link>
            <Routes>
              <Route path={callback} element={<AuthZitadelCallback />} />
              <Route path="*" element={<ReturnLocation />} />
            </Routes>
          </BrowserRouter>
        </AuthProvider>
      </QueryClientProvider>,
    );
    if (phase !== "health check") await waitFor(() => expect(api.completeZitadelWebsiteAuth).toHaveBeenCalledOnce());
    if (phase !== "stay") fireEvent.click(screen.getByText("Leave sign-in"));
    const before = window.history.state;
    await act(async () => resume());
    if (phase === "stay") {
      expect(await screen.findByText("/account")).toBeTruthy();
      expect(before).toEqual({ idx: 4, key: "auth" });
    } else {
      expect(window.location.pathname + window.location.search + window.location.hash).toBe(destination);
      expect(window.history.state).toEqual(before);
      expect(before.usr).toEqual({ source: "search" });
    }
  },
);

it.each(["login", "signup", "verify", "verify-legal", "callback", "callback-legal"])(
  "rechecks only the session after %s and preserves the server's destination",
  async (flow) => {
    const next = "/search?mode=transactions&year=2024#results";
    const success = { status: "authenticated", next_path: next, user };
    const legal = { status: "legal_required", next_path: "/account", user };
    refresh.mockRejectedValueOnce(new TypeError("Network failure"));
    api.finalizeZitadelWebsiteAuth.mockResolvedValue(success);
    if (flow.startsWith("callback")) {
      window.history.replaceState(null, "", "/auth/zitadel/callback?code=single&state=state");
      api.completeZitadelWebsiteAuth.mockResolvedValue(flow === "callback" ? success : legal);
      renderPage("/auth/zitadel/callback");
    } else if (flow.startsWith("verify")) {
      api.completeEmailVerification.mockResolvedValue(flow === "verify" ? success : legal);
      renderPage("/verify-email?user_id=u1&code=single");
    } else {
      api.fetchCaptchaSiteKey.mockResolvedValue({ enabled: false });
      api.signupWithPassword.mockResolvedValue(legal);
      api.loginWithPassword.mockResolvedValue(success);
      renderPage("/" + flow + "?next=%2Faccount");
      fillCredentials();
      const button = screen.getByRole<HTMLButtonElement>("button", { name: flow === "login" ? "Sign in" : "Create account" });
      await waitFor(() => expect(button.disabled).toBe(false));
      fireEvent.click(button);
    }
    const needsTerms = flow === "signup" || flow.endsWith("-legal");
    if (needsTerms) {
      fireEvent.click(await screen.findByRole("checkbox"));
      fireEvent.click(screen.getByRole("button", { name: "Continue" }));
    }
    const retry = await screen.findByRole("button", { name: "Retry session check" });
    expect(screen.getByRole("alert").textContent).toContain("confirm your session");
    const step = screen.getByRole("heading", { name: "Finish signing in" });
    expect(step.contains(document.activeElement)).toBe(true);
    expect(screen.queryByLabelText("Password")).toBeNull();
    expect(screen.queryByText("Account overview")).toBeNull();
    fireEvent.click(retry);
    expect(await screen.findByText(next)).toBeTruthy();
    expect(refresh).toHaveBeenCalledTimes(2);
    expect(api.loginWithPassword).toHaveBeenCalledTimes(Number(flow === "login"));
    expect(api.signupWithPassword).toHaveBeenCalledTimes(Number(flow === "signup"));
    expect(api.completeEmailVerification).toHaveBeenCalledTimes(Number(flow.startsWith("verify")));
    expect(api.completeZitadelWebsiteAuth).toHaveBeenCalledTimes(Number(flow.startsWith("callback")));
    expect(api.finalizeZitadelWebsiteAuth).toHaveBeenCalledTimes(Number(needsTerms));
  },
);

it("keeps the focus in the page when a retried session check fails again", async () => {
  refresh.mockRejectedValue(new Error("Unavailable"));
  api.loginWithPassword.mockResolvedValue({ status: "authenticated", next_path: "/account", user });
  renderPage("/login");
  fillCredentials();
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
  const retry = await screen.findByRole("button", { name: "Retry session check" });
  retry.focus();
  fireEvent.click(retry);
  await waitFor(() => expect(refresh).toHaveBeenCalledTimes(2));
  await screen.findByRole("button", { name: "Retry session check" });
  const step = screen.getByRole("heading", { name: "Finish signing in" });
  expect(step.contains(document.activeElement)).toBe(true);
});

it("returns a declined session to a fresh sign-in form with the same destination", async () => {
  refresh.mockRejectedValueOnce(new ApiError({ status: 401, message: "Sign in required." }));
  api.loginWithPassword.mockResolvedValue({ status: "authenticated", next_path: "/favorites", user });
  renderPage("/login?next=%2Ffavorites");
  fillCredentials();
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
  const back = await screen.findByRole("link", { name: "Back to sign in" });
  expect(back.getAttribute("href")).toBe("/login?next=%2Ffavorites");
  expect(screen.queryByRole("button", { name: "Retry session check" })).toBeNull();
  fireEvent.click(back);
  expect(screen.getByLabelText<HTMLInputElement>("Password").value).toBe("");
  expect(api.loginWithPassword).toHaveBeenCalledOnce();
});

it("resumes an MCP authorization only after a successful session check", async () => {
  const next = "/v1/auth/oauth/authorize?client_id=test&state=request";
  const redirect = vi.spyOn(authNext, "navigateToNextPath").mockImplementation(() => {});
  refresh.mockRejectedValueOnce(new Error("Unavailable"));
  api.completeEmailVerification.mockResolvedValue({ status: "authenticated", next_path: next, user });
  renderPage("/verify-email?user_id=u1&code=single");
  const retry = await screen.findByRole("button", { name: "Retry session check" });
  expect(redirect).not.toHaveBeenCalled();
  fireEvent.click(retry);
  await waitFor(() => expect(redirect).toHaveBeenCalledExactlyOnceWith(expect.any(Function), next, { replace: true }));
  expect(api.completeEmailVerification).toHaveBeenCalledOnce();
});

it("shows a signed-in person the changed terms once and then resumes the MCP authorization", async () => {
  const next = "/v1/auth/oauth/authorize?client_id=test&state=request";
  const redirect = vi.spyOn(authNext, "navigateToNextPath").mockImplementation(() => {});
  api.fetchMe.mockResolvedValue({ user });
  api.fetchPendingLegalDocuments.mockResolvedValue({
    documents: [{ document: "privacy", current_version: privacyVersion, accepted_version: "2026-03-11" }],
  });
  api.finalizeZitadelWebsiteAuth.mockResolvedValue({ status: "authenticated", next_path: next, user });
  render(
    <QueryClientProvider client={new QueryClient()}>
      <AuthProvider>
        <MemoryRouter initialEntries={[`/login?next=${encodeURIComponent(next)}&terms=required`]}>
          <Routes><Route path="/login" element={<Login />} /></Routes>
        </MemoryRouter>
      </AuthProvider>
    </QueryClientProvider>,
  );
  const checkbox = await screen.findByRole("checkbox", { name: "I have read and agree to the updated Privacy Policy" });
  expect(screen.getByRole("heading", { level: 1, name: "Privacy Policy update" })).toBeTruthy();
  expect(screen.getByText(/You accepted the version dated March 11, 2026/)).toBeTruthy();
  expect(screen.getByText("Saved items.")).toBeTruthy();
  expect(screen.getByText(/The Terms of Service and License have not changed/)).toBeTruthy();
  expect(screen.getByRole("button", { name: "See every edit to the Privacy Policy" })).toBeTruthy();
  expect(screen.getByText(email)).toBeTruthy();
  expect(screen.queryByText(/finish creating or reactivating/)).toBeNull();
  expect(screen.queryByLabelText("Password")).toBeNull();
  expect(redirect).not.toHaveBeenCalled();
  fireEvent.click(checkbox);
  fireEvent.click(screen.getByRole("button", { name: "Continue" }));
  await waitFor(() => expect(redirect).toHaveBeenCalledExactlyOnceWith(expect.any(Function), next, { replace: true }));
  expect(api.finalizeZitadelWebsiteAuth).toHaveBeenCalledOnce();
});

it("shows the sign-in form when the terms link opens without a session", async () => {
  api.loginWithPassword.mockResolvedValue({
    status: "legal_required", next_path: "/favorites", legal_documents_changed: true, user,
    legal_pending_documents: [
      { document: "tos", current_version: "2026-03-11", accepted_version: "2025-12-21" },
      { document: "license", current_version: "2026-03-11", accepted_version: null },
    ],
  });
  renderPage("/login?next=%2Ffavorites&terms=required");
  fillCredentials();
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
  expect(await screen.findByRole("heading", { level: 1, name: "Updates to our terms" })).toBeTruthy();
  expect(screen.getByRole("heading", { level: 2, name: "Terms of Service" })).toBeTruthy();
  expect(screen.getByRole("heading", { level: 2, name: "License" })).toBeTruthy();
  expect(screen.getByText(/You have not accepted this document before/)).toBeTruthy();
  expect(screen.getByText(/The Privacy Policy has not changed since you accepted it/)).toBeTruthy();
  // The license had no earlier text to compare with.
  expect(screen.getAllByRole("button", { name: /See every edit/ })).toHaveLength(1);
});

const renderTermsStep = () => render(
  <QueryClientProvider client={new QueryClient()}>
    <AuthProvider>
      <MemoryRouter initialEntries={["/login?next=%2Ffavorites&terms=required"]}>
        <Routes>
          <Route path="/login" element={<Login />} />
          <Route path="/favorites" element={<p>Favorites page</p>} />
        </Routes>
      </MemoryRouter>
    </AuthProvider>
  </QueryClientProvider>,
);

it.each([true, false])("names all documents and claims nothing when their list cannot load (online: %s)", async (online) => {
  onlineManager.setOnline(online);
  api.fetchMe.mockResolvedValue({ user });
  api.fetchPendingLegalDocuments.mockRejectedValue(new Error("down"));
  renderTermsStep();
  expect(await screen.findByRole("heading", { level: 1, name: "Updates to our terms" })).toBeTruthy();
  expect(screen.getByRole("checkbox", {
    name: "I have read and agree to the Terms of Service, Privacy Policy, and License",
  })).toBeTruthy();
  expect(screen.queryByText(/You accepted the version/)).toBeNull();
  expect(screen.queryByText(/not changed since/)).toBeNull();
  onlineManager.setOnline(true);
});

it.each(["callback", "verify"])("names the changed document and keeps the step after a failed try (%s)", async (page) => {
  const legal = {
    status: "legal_required", next_path: "/favorites", user, legal_documents_changed: true,
    legal_pending_documents: [{ document: "privacy", current_version: privacyVersion, accepted_version: "2026-03-11" }],
  };
  api.finalizeZitadelWebsiteAuth
    .mockRejectedValueOnce(new Error("Please try again."))
    .mockResolvedValueOnce({ status: "authenticated", next_path: "/favorites", user });
  if (page === "callback") {
    window.history.replaceState(null, "", "/auth/zitadel/callback?code=single&state=state");
    api.completeZitadelWebsiteAuth.mockResolvedValue(legal);
    renderPage("/auth/zitadel/callback");
  } else {
    api.completeEmailVerification.mockResolvedValue(legal);
    renderPage("/verify-email?user_id=u1&code=single");
  }
  expect(await screen.findByRole("heading", { level: 1, name: "Privacy Policy update" })).toBeTruthy();
  fireEvent.click(screen.getByRole("checkbox", { name: "I have read and agree to the updated Privacy Policy" }));
  fireEvent.click(screen.getByRole("button", { name: "Continue" }));
  expect(await screen.findByText("Please try again.")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Continue" }));
  expect(await screen.findByText("My favorites")).toBeTruthy();
});

it("continues when the documents were accepted in another tab", async () => {
  api.fetchMe.mockResolvedValue({ user });
  api.fetchPendingLegalDocuments.mockResolvedValue({ documents: [] });
  renderTermsStep();
  expect(await screen.findByText("Favorites page")).toBeTruthy();
  expect(api.finalizeZitadelWebsiteAuth).not.toHaveBeenCalled();
});

it("keeps the sign-up text of the terms prompt for a new account", async () => {
  api.fetchCaptchaSiteKey.mockResolvedValue({ enabled: false });
  api.signupWithPassword.mockResolvedValue({ status: "legal_required", user });
  renderPage("/signup");
  const submit = screen.getByRole("button", { name: "Create account" }) as HTMLButtonElement;
  await waitFor(() => expect(submit.disabled).toBe(false));
  fillCredentials();
  fireEvent.click(submit);
  expect(await screen.findByText(/finish creating or reactivating/)).toBeTruthy();
  expect(screen.getByRole("heading", { level: 1, name: "Create account" })).toBeTruthy();
  expect(screen.queryByRole("button", { name: /See every edit/ })).toBeNull();
});

it("does not redirect when a session check finishes after leaving the page", async () => {
  const redirect = vi.spyOn(authNext, "navigateToNextPath").mockImplementation(() => {});
  let finish!: () => void;
  refresh.mockReturnValueOnce(new Promise<undefined>(resolve => { finish = () => resolve(undefined); }));
  api.loginWithPassword.mockResolvedValue({ status: "authenticated", next_path: "/favorites", user });
  renderPage("/login");
  fillCredentials();
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
  await screen.findByText("Checking your session…");
  cleanup();
  await act(async () => finish());
  expect(redirect).not.toHaveBeenCalled();
});

it.each([
  "/search?mode=sections&q=ticking+fee&year=2024&page=2#results",
  "/agreements/9f45d61f-17b5-5ffb-97b8-ce1287d0a6e9?focusSectionUuid=614a44d6-704f-5106-b6d0-2fc6565fc230&from=%2Fsearch%3Fyear%3D2024#s5.2(c)",
  "/agreements/e6ef8e96-61a9-57cf-b90f-0f57cf7e7d12/transaction-structure?view=figures#figure-heading",
])("returns directly to %s after signing in", async (destination) => {
  api.loginWithPassword.mockImplementation(async ({ next }: { next: string }) => ({
    status: "authenticated", next_path: next, user,
  }));
  renderPage(authNext.buildLoginPathWithNext(destination));
  fillCredentials();
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
  expect(await screen.findByText(destination)).toBeTruthy();
  expect(api.loginWithPassword).toHaveBeenCalledWith({ email, password, next: destination });
});

it.each(["leave", "retry"])("does not replay an offline signup on reconnect (%s)", async (action) => {
  api.fetchCaptchaSiteKey.mockResolvedValue({ enabled: false });
  api.signupWithPassword.mockRejectedValueOnce(new Error("Check your connection and try again."))
    .mockResolvedValueOnce({ status: "legal_required", user });
  renderPage("/signup");
  fillCredentials();
  const submit = screen.getByRole("button", { name: "Create account" }) as HTMLButtonElement;
  await waitFor(() => expect(submit.disabled).toBe(false));
  const wasOnline = onlineManager.isOnline();
  try {
    onlineManager.setOnline(false);
    fireEvent.click(submit);
    expect(await screen.findByText("Check your connection and try again.")).toBeTruthy();
    expect(api.signupWithPassword).toHaveBeenCalledWith(expect.objectContaining({ email, password }));
    const edited = { email: "other@example.com", password: "different-password" };
    fireEvent.change(screen.getByLabelText("Email"), { target: { value: edited.email } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: edited.password } });
    if (action === "leave") fireEvent.click(screen.getByRole("link", { name: "Sign in" }));
    await act(async () => onlineManager.setOnline(true));
    expect(api.signupWithPassword).toHaveBeenCalledOnce();
    if (action === "retry") {
      fireEvent.click(submit);
      expect(await screen.findByRole("checkbox")).toBeTruthy();
      expect(api.signupWithPassword).toHaveBeenCalledTimes(2);
      expect(api.signupWithPassword).toHaveBeenLastCalledWith(expect.objectContaining(edited));
    }
  } finally {
    onlineManager.setOnline(wasOnline);
  }
});

it("preserves the destination from sign-in through signup, terms and verification", async () => {
  api.fetchCaptchaSiteKey.mockResolvedValue({ enabled: false });
  api.signupWithPassword.mockResolvedValue({ status: "legal_required", user });
  api.finalizeZitadelWebsiteAuth.mockResolvedValue({ status: "verification_required", user });
  api.loginWithPassword.mockResolvedValue({ status: "authenticated", next_path: "/favorites", user });
  renderPage("/login?next=%2Ffavorites");
  expect(api.fetchCaptchaSiteKey).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("link", { name: "Create account" }));
  const submit = screen.getByRole("button", { name: "Create account" }) as HTMLButtonElement;
  await waitFor(() => expect(submit.disabled).toBe(false));
  fillCredentials();
  fireEvent.change(screen.getByLabelText(/First name/), { target: { value: "Sam" } });
  fireEvent.click(submit);
  const checkbox = await screen.findByRole("checkbox");
  expect(api.signupWithPassword).toHaveBeenCalledWith({
    email, password, first_name: "Sam", next: "/favorites",
  });
  fireEvent.click(checkbox);
  fireEvent.click(screen.getByRole("button", { name: "Continue" }));
  expect(await screen.findByText("Check your email")).toBeTruthy();
  expect(api.finalizeZitadelWebsiteAuth).toHaveBeenCalledWith({
    checked_at_ms: expect.any(Number), docs: ["tos", "privacy", "license"],
  });
  expect(refresh).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("link", { name: "Sign in" }));
  expect(screen.getByDisplayValue(email)).toBeTruthy();
  fillCredentials();
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
  expect(await screen.findByText("My favorites")).toBeTruthy();
  expect(api.loginWithPassword).toHaveBeenCalledWith({ email, password, next: "/favorites" });
  expect(refresh).toHaveBeenCalledOnce();
});

// The server gives a new account and an existing verified one the same answer, and the
// owner of the verified one gets another email.
it("claims no sent email after sign-up, and leads an existing account on", async () => {
  api.fetchCaptchaSiteKey.mockResolvedValue({ enabled: false });
  api.signupWithPassword.mockResolvedValue({ status: "verification_required", next_path: "/favorites", user });
  api.resendEmailVerification
    .mockRejectedValueOnce(new ApiError({ status: 429, message: "Too many requests." }))
    .mockResolvedValueOnce({ status: "verification_required", user: { email } });
  renderPage("/signup?next=%2Ffavorites");
  const submit = screen.getByRole<HTMLButtonElement>("button", { name: "Create account" });
  await waitFor(() => expect(submit.disabled).toBe(false));
  fillCredentials();
  fireEvent.click(submit);
  await screen.findByText("Check your email");
  expect(document.body.textContent).toContain(
    `A new account for ${email} gets an email with a link. Open the link to verify your address.`,
  );
  const request = screen.getByRole("button", { name: "Request a new email" });
  fireEvent.click(request);
  expect(await screen.findByRole("heading", { name: "Could not send the email" })).toBeTruthy();
  fireEvent.click(request);
  expect(await screen.findByRole("button", { name: "New email requested" })).toBeTruthy();
  expect(document.body.textContent).not.toMatch(/\bsent\b/i);
  const account = `email=${encodeURIComponent(email)}&next=%2Ffavorites`;
  expect(screen.getByRole("link", { name: "Sign in" }).getAttribute("href")).toBe(`/login?${account}`);
  const reset = screen.getByRole("link", { name: "reset your password" });
  expect(reset.getAttribute("href")).toBe(`/reset-password?${account}`);
  fireEvent.click(reset);
  expect(screen.getByLabelText<HTMLInputElement>("Email").value).toBe(email);
  expect(screen.getByRole("link", { name: "Back to sign in" }).getAttribute("href")).toBe("/login?next=%2Ffavorites");
});

it("keeps the request for a new email within reach when it fails after a sign-in", async () => {
  api.loginWithPassword.mockRejectedValue(
    new ApiError({ status: 400, message: "Verify your email before signing in." }),
  );
  api.resendEmailVerification.mockRejectedValue(new ApiError({ status: 429, message: "Too many requests." }));
  renderPage("/login");
  fillCredentials();
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
  fireEvent.click(await screen.findByRole("button", { name: "Resend verification email" }));
  expect(await screen.findByRole("heading", { name: "Could not send the email" })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Request a new email" })).toBeTruthy();
});

it.each([true, false])("returns from a new verification tab after closing signup (terms first %s)", async (termsFirst) => {
  const next = "/search?mode=deals&year=2024&page=2#results";
  const pending = { status: "verification_required", next_path: next, user };
  const legal = { status: "legal_required", next_path: "/account", user };
  const verified = { status: "authenticated", next_path: next, user };
  api.fetchCaptchaSiteKey.mockResolvedValue({ enabled: false });
  api.signupWithPassword.mockResolvedValue(termsFirst ? legal : pending);
  api.finalizeZitadelWebsiteAuth.mockResolvedValue(termsFirst ? pending : verified);
  api.completeEmailVerification.mockResolvedValue(termsFirst ? verified : legal);
  renderPage("/signup?next=" + encodeURIComponent(next));
  const submit = screen.getByRole("button", { name: "Create account" }) as HTMLButtonElement;
  await waitFor(() => expect(submit.disabled).toBe(false));
  fillCredentials();
  fireEvent.click(submit);
  async function acceptTerms() {
    fireEvent.click(await screen.findByRole("checkbox"));
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));
  }
  if (termsFirst) await acceptTerms();
  expect(await screen.findByText("Check your email")).toBeTruthy();
  cleanup();
  renderPage("/verify-email?user_id=provider-123&code=one-time-code&org_id=test");
  if (!termsFirst) await acceptTerms();
  expect(await screen.findByText(next)).toBeTruthy();
  expect(api.completeEmailVerification).toHaveBeenCalledWith({
    user_id: "provider-123", code: "one-time-code", next: "/account",
  });
});

it("requires a fresh CAPTCHA token after a failed signup", async () => {
  api.fetchCaptchaSiteKey.mockResolvedValue({ enabled: true, site_key: "test" });
  api.signupWithPassword.mockRejectedValueOnce(new Error("Try a different password."));
  const reset = vi.fn();
  const widget = vi.fn(() => "widget");
  vi.stubGlobal("turnstile", { render: widget, reset, remove: vi.fn() });
  renderPage("/signup");
  fillCredentials();
  const submit = screen.getByRole("button", { name: "Create account" }) as HTMLButtonElement;
  await waitFor(() => expect(widget).toHaveBeenCalledOnce());
  expect(submit.disabled).toBe(true);
  const options = vi.mocked(window.turnstile!.render).mock.calls[0][1];
  act(() => options.callback?.("token"));
  fireEvent.click(submit);
  expect(await screen.findByText("Try a different password.")).toBeTruthy();
  expect(api.signupWithPassword).toHaveBeenCalledWith(expect.objectContaining({ captcha_token: "token" }));
  await waitFor(() => expect(reset).toHaveBeenCalledWith("widget"));
  expect(submit.disabled).toBe(true);
  act(() => options.callback?.("fresh"));
  expect(submit.disabled).toBe(false);
});

it.each(["/signup", "/reset-password"])("keeps %s blocked until settings load, then retries without losing input", async (path) => {
  api.fetchCaptchaSiteKey.mockRejectedValueOnce(new Error("Unavailable"))
    .mockResolvedValueOnce({ enabled: false });
  renderPage(path);
  fireEvent.change(screen.getByLabelText("Email"), { target: { value: email } });
  const button = screen.getByRole("button", {
    name: path === "/signup" ? "Create account" : "Send reset link",
  }) as HTMLButtonElement;
  const retry = await screen.findByRole("button", { name: "Retry CAPTCHA" });
  expect(button.disabled).toBe(true);
  fireEvent.submit(button.form!);
  expect(api.requestPasswordReset).not.toHaveBeenCalled();
  expect(api.signupWithPassword).not.toHaveBeenCalled();
  fireEvent.click(retry);
  await waitFor(() => expect(button.disabled).toBe(false));
  expect(screen.getByDisplayValue(email)).toBeTruthy();
  expect(api.fetchCaptchaSiteKey).toHaveBeenCalledTimes(2);
});

it("returns to the page or app request that a password reset started from", async () => {
  const next = "/v1/auth/oauth/authorize?client_id=test&state=request";
  async function requestReset(path: string) {
    renderPage(path);
    fireEvent.change(screen.getByLabelText("Email"), { target: { value: email } });
    const button = screen.getByRole<HTMLButtonElement>("button", { name: "Send reset link" });
    await waitFor(() => expect(button.disabled).toBe(false));
    fireEvent.click(button);
    await screen.findByText("Check your email");
    cleanup();
  }
  const signInHref = () => screen.getByRole("link", { name: "Back to sign in" }).getAttribute("href");
  // The emailed link opens in a new tab and does not name the destination.
  const openEmail = () => renderPage("/reset-password/confirm?user_id=u1&code=once&org_id=test");
  api.fetchCaptchaSiteKey.mockResolvedValue({ enabled: false });
  api.confirmPasswordReset.mockResolvedValue({ status: "updated" });

  await requestReset(`/reset-password?next=${encodeURIComponent(next)}`);
  openEmail();
  expect(signInHref()).toBe(`/login?next=${encodeURIComponent(next)}`);
  for (const label of ["New password", "Confirm password"]) {
    fireEvent.change(screen.getByLabelText(label), { target: { value: password } });
  }
  fireEvent.click(screen.getByRole("button", { name: "Update password" }));
  await screen.findByRole("heading", { name: "Password updated" });
  expect(signInHref()).toBe(`/login?next=${encodeURIComponent(next)}`);
  cleanup();

  // It serves one reset, and only for one hour.
  openEmail();
  expect(signInHref()).toBe("/login");
  cleanup();
  await requestReset("/reset-password?next=%2Ffavorites");
  await requestReset("/reset-password");
  openEmail();
  expect(signInHref()).toBe("/login");
  cleanup();
  await requestReset("/reset-password?next=%2Ffavorites");
  vi.spyOn(Date, "now").mockReturnValue(Date.now() + 61 * 60 * 1000);
  openEmail();
  expect(signInHref()).toBe("/login");
});

it("forgets where a password reset started from after a sign-in", async () => {
  localStorage.setItem("pandects:reset-return", `${Date.now()} /favorites`);
  api.loginWithPassword.mockResolvedValue({ status: "authenticated", next_path: "/favorites", user });
  renderPage("/login?next=%2Ffavorites");
  fillCredentials();
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
  await waitFor(() => expect(refresh).toHaveBeenCalled());
  cleanup();
  renderPage("/reset-password/confirm?user_id=u1&code=once&org_id=test");
  expect(screen.getByRole("link", { name: "Back to sign in" }).getAttribute("href")).toBe("/login");
});

it.each(["error", "load"])("replaces a failed CAPTCHA script after %s and ignores callbacks from a failed widget", async (event) => {
  api.fetchCaptchaSiteKey.mockResolvedValue({ enabled: true, site_key: "test" });
  renderPage("/reset-password");
  fireEvent.change(screen.getByLabelText("Email"), { target: { value: email } });
  const button = screen.getByRole("button", { name: "Send reset link" }) as HTMLButtonElement;
  const script = () => document.querySelector<HTMLScriptElement>('script[data-turnstile="true"]');
  await waitFor(() => expect(script()).toBeTruthy());
  const first = script()!;
  fireEvent(first, new Event(event));
  fireEvent.click(await screen.findByRole("button", { name: "Retry CAPTCHA" }));
  expect(first.isConnected).toBe(false);
  expect(button.disabled).toBe(true);
  const widget = vi.fn(() => "widget");
  const reset = vi.fn();
  vi.stubGlobal("turnstile", { render: widget, reset, remove: vi.fn() });
  fireEvent.load(script()!);
  await waitFor(() => expect(widget).toHaveBeenCalledOnce());
  const calls = vi.mocked(window.turnstile!.render).mock.calls;
  const failed = calls[0][1];
  act(() => failed["error-callback"]?.());
  fireEvent.click(screen.getByRole("button", { name: "Retry CAPTCHA" }));
  await waitFor(() => expect(widget).toHaveBeenCalledTimes(2));
  act(() => failed.callback?.("stale"));
  expect(button.disabled).toBe(true);
  act(() => calls[1][1].callback?.("fresh"));
  fireEvent.click(button);
  expect(await screen.findByText("Check your email")).toBeTruthy();
  expect(api.requestPasswordReset).toHaveBeenCalledWith({ email, captcha_token: "fresh" });
  await waitFor(() => expect(reset).toHaveBeenCalledWith("widget"));
  expect(button.disabled).toBe(true);
});

it.each([true, false])("only opens Google for the current form (leave=%s)", async (leave) => {
  let resolve!: (value: { authorize_url: string }) => void;
  const pending = new Promise<{ authorize_url: string }>((done) => { resolve = done; });
  api.startZitadelGoogleWebsiteAuth.mockReturnValueOnce(pending);
  api.fetchCaptchaSiteKey.mockResolvedValue({ enabled: false });
  renderPage("/login?next=%2Ffavorites");
  fireEvent.click(screen.getByRole("button", { name: "Continue with Google" }));
  expect(api.startZitadelGoogleWebsiteAuth).toHaveBeenCalledWith("/favorites");
  if (leave) {
    fireEvent.click(screen.getByRole("link", { name: "Forgot password?" }));
    await screen.findByRole("heading", { name: /reset/i });
  }
  const assign = vi.fn();
  const authorize_url = "https://example.invalid/authorize";
  vi.stubGlobal("window", { location: { assign } });
  try {
    resolve({ authorize_url });
    await pending;
  } finally {
    vi.unstubAllGlobals();
  }
  if (leave) expect(assign).not.toHaveBeenCalled();
  else expect(assign).toHaveBeenCalledWith(authorize_url);
});

it("offers Google signup independently of CAPTCHA and rejects off-site return URLs", async () => {
  vi.stubGlobal("turnstile", { render: vi.fn(() => "widget"), reset: vi.fn(), remove: vi.fn() });
  api.fetchCaptchaSiteKey.mockResolvedValue({ enabled: true, site_key: "test" });
  api.startZitadelGoogleWebsiteAuth.mockRejectedValue(new Error("Google unavailable."));
  renderPage("/signup?next=//other.example.com");
  fireEvent.click(screen.getByRole("button", { name: "Continue with Google" }));
  expect(await screen.findByText("Google unavailable.")).toBeTruthy();
  expect(api.startZitadelGoogleWebsiteAuth).toHaveBeenCalledWith("/account");
  expect(api.signupWithPassword).not.toHaveBeenCalled();
});

const changedTerms = {
  status: "legal_required", next_path: "/favorites", legal_documents_changed: true, user,
  legal_pending_documents: ["tos", "privacy", "license"].map((document) => ({
    document, current_version: privacyVersion, accepted_version: "2025-12-21",
  })),
};
const oauthNext = "/v1/auth/oauth/authorize?client_id=test&state=request";
const termsExpired = () => new ApiError({
  status: 400, code: "terms_prompt_expired", message: "This page expired. Please sign in again.",
});

async function pressContinue() {
  fireEvent.click(await screen.findByRole("checkbox"));
  const button = screen.getByRole("button", { name: "Continue" });
  button.focus();
  fireEvent.click(button);
  return button;
}

it.each(["login", "callback", "verify"])(
  "shows a failed terms step next to the button and keeps the focus there (%s)",
  async (flow) => {
    let fail!: (error: Error) => void;
    api.finalizeZitadelWebsiteAuth.mockReturnValueOnce(new Promise((_, reject) => { fail = reject; }));
    api.loginWithPassword.mockResolvedValue(changedTerms);
    api.completeZitadelWebsiteAuth.mockResolvedValue(changedTerms);
    api.completeEmailVerification.mockResolvedValue(changedTerms);
    if (flow === "callback") window.history.replaceState(null, "", "/auth/zitadel/callback?state=s1&id=i1&token=t1");
    renderPage({
      login: "/login", callback: "/auth/zitadel/callback", verify: "/verify-email?user_id=u1&code=123",
    }[flow]!);
    if (flow === "login") {
      fillCredentials();
      fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    }
    const button = await pressContinue();
    // The button keeps the focus while the request runs, and ignores a second press.
    expect(button.textContent).toBe("Finishing sign-in…");
    fireEvent.click(button);
    expect(document.activeElement).toBe(button);
    await act(async () => fail(new Error("Please try again.")));

    const alert = screen.getByRole("alert");
    expect(alert.textContent).toContain("Could not finish sign-in");
    expect(alert.textContent).toContain("Please try again.");
    expect(alert.nextElementSibling).toBe(button);
    expect(document.activeElement).toBe(button);
    expect(api.finalizeZitadelWebsiteAuth).toHaveBeenCalledOnce();
  },
);

it("offers a signed-in person the terms again when an AI app's terms page is too old", async () => {
  const redirect = vi.spyOn(authNext, "navigateToNextPath").mockImplementation(() => {});
  api.fetchMe.mockResolvedValue({ user });
  api.fetchPendingLegalDocuments.mockResolvedValue({ documents: changedTerms.legal_pending_documents });
  api.finalizeZitadelWebsiteAuth.mockRejectedValue(termsExpired());
  render(
    <QueryClientProvider client={new QueryClient()}>
      <AuthProvider>
        <MemoryRouter initialEntries={[`/login?next=${encodeURIComponent(oauthNext)}&terms=required`]}>
          <Routes><Route path="/login" element={<Login />} /></Routes>
        </MemoryRouter>
      </AuthProvider>
    </QueryClientProvider>,
  );
  await pressContinue();
  expect(await screen.findByText("This page expired.")).toBeTruthy();
  expect(new URL(screen.getByRole<HTMLAnchorElement>("link", { name: "Open the terms again" }).href).pathname)
    .toBe("/v1/auth/oauth/authorize");
  // Only the person's own press starts again, so two pages cannot send each other in circles.
  expect(redirect).not.toHaveBeenCalled();
  expect(screen.queryByLabelText("Password")).toBeNull();
});

it.each([
  ["/login", "sign in", "Sign in"],
  ["/signup", "create your account", "Create account"],
])("returns from an expired terms step to the form of %s", async (path, again, submit) => {
  api.fetchCaptchaSiteKey.mockResolvedValue({ enabled: false });
  api.loginWithPassword.mockResolvedValue(changedTerms);
  api.signupWithPassword.mockResolvedValue(changedTerms);
  api.finalizeZitadelWebsiteAuth.mockRejectedValue(termsExpired());
  renderPage(`${path}?next=%2Ffavorites`);
  fillCredentials();
  const button = screen.getByRole<HTMLButtonElement>("button", { name: submit });
  await waitFor(() => expect(button.disabled).toBe(false));
  fireEvent.click(button);
  await pressContinue();

  expect(await screen.findByText(`This page expired. Please ${again} again.`)).toBeTruthy();
  expect(screen.getByLabelText<HTMLInputElement>("Email").value).toBe(email);
  const passwordField = screen.getByLabelText<HTMLInputElement>("Password");
  expect(passwordField.value).toBe("");
  expect(document.activeElement).toBe(passwordField);
  // The next terms page needs a new answer.
  fireEvent.change(passwordField, { target: { value: password } });
  const retry = screen.getByRole<HTMLButtonElement>("button", { name: submit });
  await waitFor(() => expect(retry.disabled).toBe(false));
  fireEvent.click(retry);
  expect((await screen.findByRole("checkbox")).getAttribute("aria-checked")).toBe("false");
});

it.each(["callback", "verify"])("keeps the destination when the terms step of %s is too old", async (flow) => {
  const legal = { ...changedTerms, next_path: oauthNext };
  api.completeZitadelWebsiteAuth.mockResolvedValue(legal);
  api.completeEmailVerification.mockResolvedValue(legal);
  api.finalizeZitadelWebsiteAuth.mockRejectedValue(termsExpired());
  window.history.replaceState(null, "", "/auth/zitadel/callback?state=s1&id=i1&token=t1");
  renderPage(flow === "verify" ? "/verify-email?user_id=u1&code=123" : "/auth/zitadel/callback");
  await pressContinue();
  expect(await screen.findByText("This page expired. Please sign in again.")).toBeTruthy();
  expect(screen.getByRole("link", { name: "Back to sign in" }).getAttribute("href"))
    .toBe(`/login?next=${encodeURIComponent(oauthNext)}`);
});

it.each([
  ["a cancel at Google", "?id=i1&error=access_denied&error_description=", "You canceled the sign-in."],
  ["a reload", "", "Sign-in did not finish. Please try again."],
  [
    "a link with someone else's text",
    "?error=server_error&error_description=Call%20this%20number",
    "Sign-in did not finish. Please try again.",
  ],
  ["a link with an intent but no state", "?id=i1&token=t1", "Sign-in did not finish. Please try again."],
  ["an old Google page", "?state=s1&id=i1&token=t1", "Sign-in did not finish. Please try again."],
])("keeps the destination after %s", async (_case, search, message) => {
  api.fetchCaptchaSiteKey.mockResolvedValue({ enabled: false });
  api.startZitadelGoogleWebsiteAuth.mockReturnValue(new Promise(() => undefined));
  api.startZitadelGoogleWebsiteAuth.mockResolvedValueOnce({ authorize_url: "#google" });
  api.completeZitadelWebsiteAuth.mockRejectedValue(
    new ApiError({ status: 400, code: "auth_failed", message: "Invalid authorization state." }),
  );
  renderPage(`/login?next=${encodeURIComponent(oauthNext)}`);
  fireEvent.click(screen.getByRole("button", { name: "Continue with Google" }));
  await waitFor(() => expect(window.location.hash).toBe("#google"));
  cleanup();

  window.history.replaceState(null, "", `/auth/zitadel/callback${search}`);
  renderPage("/auth/zitadel/callback");
  expect(await screen.findByText(message)).toBeTruthy();
  if (search.startsWith("?state=s1")) {
    expect(api.completeZitadelWebsiteAuth).toHaveBeenCalledWith({
      intent_id: "i1", intent_token: "t1", state: "s1",
    });
  }
  fireEvent.click(screen.getByRole("button", { name: "Back to sign in" }));
  fireEvent.click(await screen.findByRole("button", { name: "Continue with Google" }));
  expect(api.startZitadelGoogleWebsiteAuth).toHaveBeenLastCalledWith(oauthNext);
});

it.each([
  ["login", changedTerms, "Updates to our terms"],
  ["login", { ...changedTerms, legal_pending_documents: changedTerms.legal_pending_documents.slice(1, 2) }, "Privacy Policy update"],
  ["login", { status: "legal_required", next_path: "/account", user }, "One more step"],
  ["login", { status: "verification_required", next_path: "/account", user }, "Check your email"],
  ["callback", changedTerms, "Updates to our terms"],
  ["callback", { status: "legal_required", next_path: "/account", user }, "One more step"],
  ["verify", changedTerms, "Updates to our terms"],
])("moves the focus, and not the browser title, to the next step (%s, case %#)", async (flow, answer, title) => {
  document.title = "Sign In | Pandects";
  api.loginWithPassword.mockResolvedValue(answer);
  api.completeZitadelWebsiteAuth.mockResolvedValue(answer);
  api.completeEmailVerification.mockResolvedValue(answer);
  if (flow === "callback") window.history.replaceState(null, "", "/auth/zitadel/callback?state=s1&id=i1&token=t1");
  renderPage({
    login: "/login", callback: "/auth/zitadel/callback", verify: "/verify-email?user_id=u1&code=123",
  }[flow]!);
  if (flow === "login") {
    fillCredentials();
    const button = screen.getByRole("button", { name: "Sign in" });
    button.focus();
    fireEvent.click(button);
  }
  const heading = await screen.findByRole("heading", { name: title });
  expect(heading.contains(document.activeElement)).toBe(true);
  // Analytics sends the browser title as the title of the page.
  expect(document.title).toBe("Sign In | Pandects");
});
