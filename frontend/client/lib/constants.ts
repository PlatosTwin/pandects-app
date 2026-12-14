/**
 * Application constants
 */

// Pagination
export const DEFAULT_PAGE_SIZE = 25;
export const DEFAULT_PAGE = 1;

// UI Constants
export const TEXT_TRUNCATION_LENGTH = 40;

export const FIRST_FILTERABLE_YEAR = 2000;
export const CURRENT_YEAR = new Date().getFullYear();
export const AVAILABLE_YEARS = Array.from(
  { length: CURRENT_YEAR - FIRST_FILTERABLE_YEAR + 1 },
  (_, index) => String(CURRENT_YEAR - index),
);

// Transaction filter options
export const TRANSACTION_CONSIDERATION_OPTIONS = [
  "stock",
  "cash",
  "assets",
  "mixed",
  "unknown",
];

export const TARGET_TYPE_OPTIONS = ["public", "private"];

export const ACQUIRER_TYPE_OPTIONS = ["public", "private"];

export const DEAL_STATUS_OPTIONS = ["pending", "complete", "cancelled"];

export const ATTITUDE_OPTIONS = ["friendly", "hostile", "unsolicited"];

export const DEAL_TYPE_OPTIONS = [
  "merger",
  "stock_acquisition",
  "asset_acquisition",
  "tender_offer",
  "membership_interest_purchase",
];

export const PURPOSE_OPTIONS = ["strategic", "financial"];

export const PE_OPTIONS = ["true", "false"];

export const TRANSACTION_PRICE_OPTIONS = [
  "0 - 100M",
  "100M - 250M",
  "250M - 500M",
  "500M - 750M",
  "750M - 1B",
  "1B - 2B",
  "2B - 5B",
  "5B - 10B",
  "10B - 20B",
  "20B+",
];
