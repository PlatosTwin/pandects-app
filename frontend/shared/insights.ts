// Response types for the dataset overview, leaderboard and trends endpoints,
// generated from the backend spec (shared/api.gen.ts).
import type { components } from "./api.gen";

type Schemas = components["schemas"];

// v1/agreements-summary
export type AgreementsSummaryResponse = Schemas["AgreementsSummaryResponse"];

// v1/agreements-status-summary
export type AgreementStatusYearRow = Schemas["AgreementStatusYearRow"];
export type MetadataFieldCoverageRow = Schemas["MetadataFieldCoverageRow"];
export type AgreementStatusSummaryResponse = Schemas["AgreementStatusSummaryResponse"];

// v1/agreements-deal-types-summary
export type AgreementDealTypeYearRow = Schemas["AgreementDealTypeYearRow"];
export type AgreementDealTypeSummaryResponse = Schemas["AgreementDealTypeSummaryResponse"];

// v1/counsel-leaderboards
export type CounselLeaderboardSide = Schemas["CounselLeaderboardSide"];
export type CounselLeaderboardResponse = Schemas["CounselLeaderboardResponse"];

// v1/agreement-trends
export type AgreementTrendsResponse = Schemas["AgreementTrendsResponse"];

// v1/changelog
export type ChangelogResponse = Schemas["ChangelogResponse"];

// v1/dumps (one entry of the array)
export type DumpInfo = Schemas["DumpEntry"];
