/**
 * Shared formatting utilities for consistent data display across the application
 */

const DATE_ONLY_RE = /^\d{4}-\d{2}-\d{2}$/;

function parseDateValue(value: string): Date | null {
  const trimmed = value.trim();
  if (!trimmed) return null;

  if (DATE_ONLY_RE.test(trimmed)) {
    const [yearText, monthText, dayText] = trimmed.split("-");
    const year = Number(yearText);
    const monthIndex = Number(monthText) - 1;
    const day = Number(dayText);
    const dt = new Date(year, monthIndex, day);
    return Number.isNaN(dt.getTime()) ? null : dt;
  }

  const dt = new Date(trimmed);
  return Number.isNaN(dt.getTime()) ? null : dt;
}

/**
 * Formats a date string to a short date format (e.g., "Jan 15, 2024")
 * @param value - Date string or null
 * @param timeZone - Zone to render in; defaults to the viewer's. Tests pass it
 *   so a datetime input renders the same day regardless of the runner's zone.
 * @returns Formatted date string or "—" if invalid/null
 */
export function formatDateValue(
  value?: string | null,
  timeZone?: string,
): string {
  if (!value) return "—";
  const dt = parseDateValue(value);
  if (!dt) return "—";
  return new Intl.DateTimeFormat("en-US", {
    timeZone,
    year: "numeric",
    month: "short",
    day: "2-digit",
  }).format(dt);
}

/**
 * Formats a date string with the time of day (e.g., "Jan 15, 2024, 2:05 PM")
 * @param value - Date string or null
 * @param timeZone - Zone to render in; defaults to the viewer's
 * @returns Formatted string or "—" if invalid/null
 */
export function formatDateTimeValue(
  value?: string | null,
  timeZone?: string,
): string {
  if (!value) return "—";
  const dt = parseDateValue(value);
  if (!dt) return "—";
  return new Intl.DateTimeFormat("en-US", {
    timeZone,
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "numeric",
    minute: "2-digit",
  }).format(dt);
}

/**
 * Formats a number with locale-specific formatting
 * @param value - Number or null
 * @param options - Intl.NumberFormatOptions
 * @returns Formatted number string or "—" if null/undefined
 */
export function formatNumberValue(
  value?: number | null,
  options?: Intl.NumberFormatOptions,
): string {
  if (value === null || value === undefined) return "—";
  return new Intl.NumberFormat("en-US", {
    maximumFractionDigits: 3,
    ...options,
  }).format(value);
}

export function formatCompactCurrencyValue(value?: number | null): string {
  if (value === null || value === undefined) return "—";
  const absoluteValue = Math.abs(value);
  const sign = value < 0 ? "-" : "";
  const compact = (scaledValue: number, suffix: string): string => {
    const maximumFractionDigits =
      scaledValue >= 100 ? 0 : scaledValue >= 10 ? 1 : 2;
    const rounded = new Intl.NumberFormat("en-US", {
      maximumFractionDigits,
      minimumFractionDigits: 0,
    }).format(scaledValue);
    return `${sign}$${rounded}${suffix}`;
  };

  if (absoluteValue >= 1_000_000_000) {
    return compact(absoluteValue / 1_000_000_000, "B");
  }
  if (absoluteValue >= 1_000_000) {
    return compact(absoluteValue / 1_000_000, "M");
  }
  if (absoluteValue >= 1_000) {
    return compact(absoluteValue / 1_000, "K");
  }
  return `${sign}$${new Intl.NumberFormat("en-US", {
    maximumFractionDigits: 0,
  }).format(absoluteValue)}`;
}

const COUNT_FORMAT = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });

/**
 * Formats a whole-number count with en-US grouping (1234.5 -> "1,235")
 * @param value - Number or null; null and undefined format as "0"
 * @returns Formatted count string
 */
export function formatCount(value: number | null | undefined): string {
  return COUNT_FORMAT.format(value ?? 0);
}

/**
 * Formats a value that is already a percent (0-100) with fixed decimals
 * @param value - Percent value, e.g. 12.34
 * @param fractionDigits - Decimals to show; defaults to 1 ("12.3%")
 * @returns Formatted percent string
 */
export function formatPercent(value: number, fractionDigits = 1): string {
  return `${value.toFixed(fractionDigits)}%`;
}

const NUMBER_FORMAT = new Intl.NumberFormat("en-US");

/**
 * Formats a number with en-US grouping and up to 3 decimals (1234.5 -> "1,234.5")
 * @param value - Number
 * @returns Formatted number string
 */
export function formatNumber(value: number): string {
  return NUMBER_FORMAT.format(value);
}

/**
 * Formats an enum value by converting underscores to spaces and capitalizing
 * @param value - Enum string or null
 * @returns Formatted string or "—" if null/undefined
 */
export function formatEnumValue(value?: string | null): string {
  if (!value) return "—";
  return String(value)
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

/**
 * Formats a boolean value
 * @param value - Boolean, a 0/1 flag (the API's `*_pe` fields), or null
 * @returns "Yes", "No", or "—"
 */
export function formatBooleanValue(value?: boolean | number | null): string {
  if (value === null || value === undefined) return "—";
  return value ? "Yes" : "No";
}

/**
 * Formats a text value, returning "—" for null/undefined/empty
 * @param value - String or null
 * @returns String value or "—"
 */
export function formatTextValue(value?: string | null): string {
  if (value === null || value === undefined || value === "") return "—";
  return String(value);
}

/** Compressed download size in decimal MB or GB, as labeled. */
export function formatDumpSize(bytes?: number | null): string {
  if (!bytes) return "—";
  return bytes >= 1e9
    ? `${(bytes / 1e9).toFixed(2)} GB`
    : `${(bytes / 1e6).toFixed(1)} MB`;
}
