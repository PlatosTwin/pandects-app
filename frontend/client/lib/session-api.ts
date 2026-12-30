import type { components } from "@shared/api.gen";
import { apiGet, apiPost } from "@/lib/api/client";

type Schemas = components["schemas"];

// Every page loads this file. The other account calls are in auth-api.ts,
// which loads with the pages that make them.

export async function fetchMe() {
  return apiGet<Schemas["AuthMeResponse"]>("v1/auth/me");
}

export async function logoutSession() {
  return apiPost<Schemas["AuthStatusResponse"]>("v1/auth/logout");
}
