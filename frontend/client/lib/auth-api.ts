import type { components } from "@shared/api.gen";
import { apiDelete, apiGet, apiPost } from "@/lib/api/client";
import type { UsagePeriod } from "@/lib/auth-types";

// Response types are generated from the backend spec (shared/api.gen.ts).
type Schemas = components["schemas"];
type AuthFlowResponse = Schemas["AuthFlowResponse"];
type AuthStatusResponse = Schemas["AuthStatusResponse"];

export type LegalAcceptancePayload = Omit<Schemas["AuthLegalAcceptance"], "docs"> & {
  docs: ["tos", "privacy", "license"];
};

/**
 * `AuthFlowResponse` narrowed per `status`: every website sign-in status
 * carries the user, and only `authenticated` can carry a session token.
 */
export type WebsiteAuthResult =
  | (Pick<AuthFlowResponse, "next_path" | "session_token"> & {
      status: "authenticated";
      user: Schemas["AuthUser"];
    })
  | (Pick<AuthFlowResponse, "next_path" | "legal_documents_changed" | "legal_pending_documents"> & {
      status: "legal_required";
      user: Schemas["AuthUser"];
    })
  | (Pick<AuthFlowResponse, "next_path"> & {
      status: "verification_required";
      user: Schemas["AuthUser"];
    });

/** `AuthFlowResponse` for the MCP-token flow of `/v1/auth/zitadel/complete`. */
export type McpTokenResult = Pick<
  AuthFlowResponse,
  "next_path" | "token_type" | "expires_in" | "scope"
> & {
  status: "mcp_token";
  access_token: string;
};

export async function fetchMe() {
  return apiGet<Schemas["AuthMeResponse"]>("v1/auth/me");
}

/** The legal documents whose current version the signed-in user has not accepted. */
export async function fetchPendingLegalDocuments() {
  return apiGet<Schemas["AuthPendingLegalDocumentsResponse"]>("v1/auth/legal/pending", undefined, {
    // The terms can be accepted without this list, so a stuck request must not hold them back.
    signal: AbortSignal.timeout(6_000),
  });
}

export async function logoutSession() {
  return apiPost<AuthStatusResponse>("v1/auth/logout");
}

export async function listApiKeys() {
  return apiGet<Schemas["AuthApiKeysResponse"]>("v1/auth/api-keys");
}

export async function createApiKey(name?: string) {
  return apiPost<Schemas["AuthCreateApiKeyResponse"]>("v1/auth/api-keys", { name });
}

export async function revokeApiKey(id: string) {
  return apiDelete<AuthStatusResponse>(`v1/auth/api-keys/${id}`);
}

export async function permanentlyDeleteApiKey(id: string) {
  return apiDelete<AuthStatusResponse>(`v1/auth/api-keys/${id}/permanent`);
}

export async function fetchUsage(params?: { period?: UsagePeriod; apiKeyId?: string }) {
  return apiGet<Schemas["AuthUsageResponse"]>("v1/auth/usage", {
    // A blank value means "not set": leave it out of the query.
    period: params?.period || undefined,
    api_key_id: params?.apiKeyId || undefined,
  });
}

export async function fetchOAuthConsentClient(
  params: Pick<Schemas["AuthOAuthConsentBody"], "client_id" | "redirect_uri">,
) {
  return apiGet<Schemas["AuthOAuthConsentClientResponse"]>(
    "v1/auth/oauth/consent/client",
    { client_id: params.client_id, redirect_uri: params.redirect_uri },
  );
}

export async function grantOAuthConsent(payload: Schemas["AuthOAuthConsentBody"]) {
  return apiPost<Schemas["AuthOAuthConsentResponse"]>("v1/auth/oauth/consent", payload);
}

export async function deleteAccount(payload: Schemas["AuthDeleteAccount"]) {
  return apiPost<AuthStatusResponse>("v1/auth/account/delete", payload);
}

export async function startZitadelGoogleWebsiteAuth(nextPath = "/account") {
  return apiGet<Schemas["AuthAuthorizeUrlResponse"]>("v1/auth/zitadel/google/start", {
    next: nextPath,
  });
}

export async function loginWithPassword(payload: Schemas["AuthPasswordLogin"]) {
  return apiPost<WebsiteAuthResult>("v1/auth/login/password", payload);
}

export async function signupWithPassword(payload: Schemas["AuthPasswordSignup"]) {
  return apiPost<WebsiteAuthResult>("v1/auth/signup/password", payload);
}

export async function requestPasswordReset(payload: Schemas["AuthPasswordResetRequest"]) {
  return apiPost<AuthStatusResponse>("v1/auth/password-reset/request", payload);
}

/** `AuthCaptchaSiteKeyResponse` narrowed on `enabled`: an enabled widget always has a site key. */
export type CaptchaSiteKeyResponse =
  | (Omit<Schemas["AuthCaptchaSiteKeyResponse"], "enabled" | "site_key"> & { enabled: false })
  | (Omit<Schemas["AuthCaptchaSiteKeyResponse"], "enabled" | "site_key"> & {
      enabled: true;
      site_key: string;
    });

export async function fetchCaptchaSiteKey() {
  return apiGet<CaptchaSiteKeyResponse>("v1/auth/captcha/site-key");
}

export async function confirmPasswordReset(payload: Schemas["AuthPasswordResetConfirm"]) {
  return apiPost<AuthStatusResponse>("v1/auth/password-reset/confirm", payload);
}

type ZitadelCompleteBody = Schemas["AuthZitadelCompleteBody"];

/** The two shapes the backend accepts: a code grant, or an IdP intent. */
export type ZitadelCompletePayload =
  | Required<Pick<ZitadelCompleteBody, "code" | "state">>
  | (Required<Pick<ZitadelCompleteBody, "intent_id" | "intent_token">> &
      Pick<ZitadelCompleteBody, "user_id">);

export async function completeZitadelWebsiteAuth(payload: ZitadelCompletePayload) {
  return apiPost<WebsiteAuthResult | McpTokenResult>("v1/auth/zitadel/complete", payload);
}

export async function finalizeZitadelWebsiteAuth(legal: LegalAcceptancePayload) {
  return apiPost<WebsiteAuthResult>("v1/auth/zitadel/finalize", { legal });
}

/**
 * `password_required`: this browser did not make the latest sign-up for the
 * email. The code is still unused; send it again with a new `password`.
 */
export type EmailVerificationResult =
  | WebsiteAuthResult
  | (Pick<AuthFlowResponse, "next_path"> & { status: "password_required" });

export async function completeEmailVerification(
  payload: Schemas["AuthEmailVerifyConfirmBody"],
) {
  return apiPost<EmailVerificationResult>("v1/auth/email/verify/confirm", payload);
}

export async function resendEmailVerification(payload: Schemas["AuthEmailVerifyResendBody"]) {
  return apiPost<Schemas["AuthVerificationResendResponse"]>(
    "v1/auth/email/verify/resend",
    payload,
  );
}

export type FlagInaccurateSource = "search_result" | "agreement_view";

export async function flagAsInaccurate(
  payload: Omit<Schemas["AuthFlagInaccurate"], "source" | "request_follow_up"> & {
    source: FlagInaccurateSource;
    request_follow_up: boolean;
  },
) {
  return apiPost<AuthStatusResponse>("v1/auth/flag-inaccurate", payload);
}
