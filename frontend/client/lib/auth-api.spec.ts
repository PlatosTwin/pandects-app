import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// Pins the exact request every auth-api call sends to `fetch`: URL, method,
// headers, body and credentials. Sign-in must not change when the module is
// refactored, so this spec runs below authFetch, at the real network boundary.

type AuthApi = typeof import("./auth-api") & typeof import("./session-api");

interface SentRequest {
  url: string;
  method: string;
  headers: Record<string, string>;
  body: string | undefined;
  credentials: RequestCredentials | undefined;
}

interface Case {
  name: string;
  call: (api: AuthApi) => Promise<unknown>;
  url: string;
  method: "GET" | "POST" | "DELETE";
  body?: unknown;
}

const CSRF = "csrf-cookie-token";

const CASES: Case[] = [
  { name: "fetchMe", call: (a) => a.fetchMe(), url: "v1/auth/me", method: "GET" },
  {
    name: "fetchPendingLegalDocuments",
    call: (a) => a.fetchPendingLegalDocuments(),
    url: "v1/auth/legal/pending",
    method: "GET",
  },
  {
    name: "logoutSession",
    call: (a) => a.logoutSession(),
    url: "v1/auth/logout",
    method: "POST",
  },
  {
    name: "listApiKeys",
    call: (a) => a.listApiKeys(),
    url: "v1/auth/api-keys",
    method: "GET",
  },
  {
    name: "createApiKey with a name",
    call: (a) => a.createApiKey("ci key"),
    url: "v1/auth/api-keys",
    method: "POST",
    body: { name: "ci key" },
  },
  {
    name: "createApiKey without a name",
    call: (a) => a.createApiKey(),
    url: "v1/auth/api-keys",
    method: "POST",
    body: {},
  },
  {
    name: "revokeApiKey",
    call: (a) => a.revokeApiKey("key-1"),
    url: "v1/auth/api-keys/key-1",
    method: "DELETE",
  },
  {
    name: "permanentlyDeleteApiKey",
    call: (a) => a.permanentlyDeleteApiKey("key-1"),
    url: "v1/auth/api-keys/key-1/permanent",
    method: "DELETE",
  },
  {
    name: "fetchUsage without params",
    call: (a) => a.fetchUsage(),
    url: "v1/auth/usage",
    method: "GET",
  },
  {
    name: "fetchUsage with period and key",
    call: (a) => a.fetchUsage({ period: "1m", apiKeyId: "key 1" }),
    url: "v1/auth/usage?period=1m&api_key_id=key+1",
    method: "GET",
  },
  {
    name: "fetchUsage with a blank key id",
    call: (a) => a.fetchUsage({ period: "1w", apiKeyId: "" }),
    url: "v1/auth/usage?period=1w",
    method: "GET",
  },
  {
    name: "fetchOAuthConsentClient",
    call: (a) =>
      a.fetchOAuthConsentClient({
        client_id: "client-1",
        redirect_uri: "https://claude.ai/cb?x=1",
      }),
    url: "v1/auth/oauth/consent/client?client_id=client-1&redirect_uri=https%3A%2F%2Fclaude.ai%2Fcb%3Fx%3D1",
    method: "GET",
  },
  {
    name: "grantOAuthConsent",
    call: (a) =>
      a.grantOAuthConsent({
        client_id: "client-1",
        redirect_uri: "https://claude.ai/cb",
        scope: "sections:read",
      }),
    url: "v1/auth/oauth/consent",
    method: "POST",
    body: {
      client_id: "client-1",
      redirect_uri: "https://claude.ai/cb",
      scope: "sections:read",
    },
  },
  {
    name: "signOutEverywhere",
    call: (a) => a.signOutEverywhere(),
    url: "v1/auth/logout/everywhere",
    method: "POST",
  },
  {
    name: "deleteAccount",
    call: (a) => a.deleteAccount({ confirm: "Delete" }),
    url: "v1/auth/account/delete",
    method: "POST",
    body: { confirm: "Delete" },
  },
  {
    name: "startZitadelGoogleWebsiteAuth default",
    call: (a) => a.startZitadelGoogleWebsiteAuth(),
    url: "v1/auth/zitadel/google/start?next=%2Faccount",
    method: "GET",
  },
  {
    name: "startZitadelGoogleWebsiteAuth with next",
    call: (a) => a.startZitadelGoogleWebsiteAuth("/search?q=a b"),
    url: "v1/auth/zitadel/google/start?next=%2Fsearch%3Fq%3Da+b",
    method: "GET",
  },
  {
    name: "loginWithPassword",
    call: (a) =>
      a.loginWithPassword({ email: "a@example.com", password: "pw", next: "/x" }),
    url: "v1/auth/login/password",
    method: "POST",
    body: { email: "a@example.com", password: "pw", next: "/x" },
  },
  {
    name: "loginWithPassword without next",
    call: (a) => a.loginWithPassword({ email: "a@example.com", password: "pw" }),
    url: "v1/auth/login/password",
    method: "POST",
    body: { email: "a@example.com", password: "pw" },
  },
  {
    name: "signupWithPassword",
    call: (a) => a.signupWithPassword({
      email: "a@example.com", password: "password", next: "/x",
      first_name: "Test", last_name: "User", captcha_token: "cap",
    }),
    url: "v1/auth/signup/password",
    method: "POST",
    body: {
      email: "a@example.com", password: "password", next: "/x",
      first_name: "Test", last_name: "User", captcha_token: "cap",
    },
  },
  {
    name: "requestPasswordReset",
    call: (a) =>
      a.requestPasswordReset({ email: "a@example.com", captcha_token: "cap" }),
    url: "v1/auth/password-reset/request",
    method: "POST",
    body: { email: "a@example.com", captcha_token: "cap" },
  },
  {
    name: "fetchCaptchaSiteKey",
    call: (a) => a.fetchCaptchaSiteKey(),
    url: "v1/auth/captcha/site-key",
    method: "GET",
  },
  {
    name: "confirmPasswordReset",
    call: (a) =>
      a.confirmPasswordReset({ user_id: "u1", code: "123", password: "new-pw" }),
    url: "v1/auth/password-reset/confirm",
    method: "POST",
    body: { user_id: "u1", code: "123", password: "new-pw" },
  },
  {
    name: "completeZitadelWebsiteAuth with code",
    call: (a) => a.completeZitadelWebsiteAuth({ code: "c", state: "s" }),
    url: "v1/auth/zitadel/complete",
    method: "POST",
    body: { code: "c", state: "s" },
  },
  {
    name: "completeZitadelWebsiteAuth with intent",
    call: (a) =>
      a.completeZitadelWebsiteAuth({
        intent_id: "i",
        intent_token: "t",
        state: "s",
        user_id: "u",
      }),
    url: "v1/auth/zitadel/complete",
    method: "POST",
    body: { intent_id: "i", intent_token: "t", state: "s", user_id: "u" },
  },
  {
    name: "finalizeZitadelWebsiteAuth",
    call: (a) =>
      a.finalizeZitadelWebsiteAuth({
        checked_at_ms: 1700000000000,
        docs: ["tos", "privacy", "license"],
      }),
    url: "v1/auth/zitadel/finalize",
    method: "POST",
    body: {
      legal: { checked_at_ms: 1700000000000, docs: ["tos", "privacy", "license"] },
    },
  },
  {
    name: "completeEmailVerification",
    call: (a) =>
      a.completeEmailVerification({ user_id: "u1", code: "123", next: "/account" }),
    url: "v1/auth/email/verify/confirm",
    method: "POST",
    body: { user_id: "u1", code: "123", next: "/account" },
  },
  {
    name: "resendEmailVerification",
    call: (a) => a.resendEmailVerification({ email: "a@example.com" }),
    url: "v1/auth/email/verify/resend",
    method: "POST",
    body: { email: "a@example.com" },
  },
  {
    name: "flagAsInaccurate",
    call: (a) =>
      a.flagAsInaccurate({
        source: "agreement_view",
        agreement_uuid: "ag-1",
        section_uuid: "sec-1",
        message: "wrong",
        request_follow_up: true,
        issue_types: ["text"],
      }),
    url: "v1/auth/flag-inaccurate",
    method: "POST",
    body: {
      source: "agreement_view",
      agreement_uuid: "ag-1",
      section_uuid: "sec-1",
      message: "wrong",
      request_follow_up: true,
      issue_types: ["text"],
    },
  },
];

function recordRequest(input: RequestInfo | URL, init: RequestInit = {}): SentRequest {
  const headers: Record<string, string> = {};
  new Headers(init.headers).forEach((value, key) => {
    headers[key] = value;
  });
  return {
    url: String(input),
    // fetch treats a missing method as GET; the wire request is the same.
    method: (init.method ?? "GET").toUpperCase(),
    headers,
    body: init.body === undefined || init.body === null ? undefined : String(init.body),
    credentials: init.credentials,
  };
}

async function loadAuthApi(transport: "cookie" | "bearer") {
  vi.resetModules();
  vi.stubEnv("VITE_AUTH_SESSION_TRANSPORT", transport);
  vi.stubGlobal("window", globalThis);
  vi.stubGlobal("document", { cookie: `pdcts_csrf=${CSRF}` });
  const sent: SentRequest[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      sent.push(recordRequest(input, init));
      return new Response(JSON.stringify({ status: "ok" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }),
  );
  const api = { ...(await import("./auth-api")), ...(await import("./session-api")) };
  const { API_BASE_URL } = await import("./api-config");
  if (transport === "bearer") {
    const { setSessionToken } = await import("./auth-session");
    setSessionToken("session-token");
  }
  return { api, sent, base: API_BASE_URL };
}

describe("auth-api request bytes", () => {
  beforeEach(() => {
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
  });
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
  });

  it.each(CASES)("cookie transport: $name", async (c) => {
    const { api, sent, base } = await loadAuthApi("cookie");
    await expect(c.call(api)).resolves.toEqual({ status: "ok" });

    expect(sent).toHaveLength(1);
    const unsafe = c.method !== "GET";
    const expectedHeaders: Record<string, string> = {};
    if (c.body !== undefined) expectedHeaders["content-type"] = "application/json";
    if (unsafe) expectedHeaders["x-csrf-token"] = CSRF;
    expect(sent[0]).toEqual({
      url: `${base}/${c.url}`,
      method: c.method,
      headers: expectedHeaders,
      body: c.body === undefined ? undefined : JSON.stringify(c.body),
      credentials: "include",
    });
  });

  it.each(CASES)("bearer transport: $name", async (c) => {
    const { api, sent, base } = await loadAuthApi("bearer");
    await c.call(api);

    expect(sent).toHaveLength(1);
    const expectedHeaders: Record<string, string> = {
      authorization: "Bearer session-token",
    };
    if (c.body !== undefined) expectedHeaders["content-type"] = "application/json";
    expect(sent[0]).toEqual({
      url: `${base}/${c.url}`,
      method: c.method,
      headers: expectedHeaders,
      body: c.body === undefined ? undefined : JSON.stringify(c.body),
      credentials: undefined,
    });
  });

  it("covers every exported request function", async () => {
    const { api } = await loadAuthApi("cookie");
    const exported = Object.entries(api)
      .filter(([, value]) => typeof value === "function")
      .map(([name]) => name)
      .sort();
    const covered = [...new Set(CASES.map((c) => c.name.split(" ")[0]))].sort();
    expect(covered).toEqual(exported);
  });
});
