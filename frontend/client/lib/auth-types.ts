// Response types are generated from the backend spec (shared/api.gen.ts).
import type { components } from "@shared/api.gen";

type Schemas = components["schemas"];

export type AuthUser = Schemas["AuthUser"];

export type ApiKeySummary = Schemas["AuthApiKeySummary"];

export type UsageByDay = Schemas["AuthUsageDay"];

export type UsagePeriod = "1w" | "1m" | "1y" | "all";
