import { useId, useState } from "react";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { AVAILABLE_YEARS, TRANSACTION_PRICE_OPTIONS } from "@/lib/constants";
import type { SearchQueryFilters } from "@shared/search";
import {
  PRICE_FIELDS,
  bucketsBetween,
  summarizeBucketRange,
  summarizeYearRange,
  yearsBetween,
  type PriceField,
  type RangeSummary,
} from "./search-ui";

const ANY = "any";

interface RangeChoice {
  values: string[];
  from: string;
  to: string;
}

// The API's list cannot distinguish Min from an explicit $0, or Any from
// the first/last year. Keep the user's choices while that list is current.
function useRangeChoice(field: PriceField | "year", values: string[], range: RangeSummary) {
  const [choices, setChoices] = useState<Record<string, RangeChoice>>({});
  const saved = choices[field];
  const choice = saved?.values === values ? saved : undefined;
  const options = field === "year" ? YEARS_ASC : TRANSACTION_PRICE_OPTIONS;
  const first = options[0];
  const last = options[options.length - 1];
  // A shared link carries only the values. Treat a lone outer edge as open.
  // All price buckets together mean $0 to Max, excluding unknown amounts.
  const openStart = range.contiguous && range.from === first && range.to !== last;
  const openEnd = range.to === last && (field !== "year" || (range.contiguous && range.from !== first));
  const from = choice?.from ?? (openStart ? ANY : range.from ?? ANY);
  const to = choice?.to ?? (openEnd ? ANY : range.to ?? ANY);
  const remember = (values: string[], from: string, to: string) => {
    setChoices((prev) => ({ ...prev, [field]: { values, from, to } }));
  };
  return { first, last, from, to, remember };
}

function RangeSelect({
  label,
  value,
  options,
  onChange,
  anyLabel,
  under = false,
}: {
  label: string;
  value: string;
  options: ReadonlyArray<{ value: string; label: string }>;
  onChange: (value: string) => void;
  anyLabel: string;
  /** The values are limits that the range stops short of. */
  under?: boolean;
}) {
  const chosen = under ? options.find((option) => option.value === value) : undefined;
  return (
    <Select value={value} onValueChange={onChange}>
      <SelectTrigger className="h-11 min-w-0 flex-1 rounded-none border-x-0 border-t-0 bg-transparent px-0 text-sm tabular-nums hover:border-primary lg:h-8" aria-label={label}>
        <SelectValue>
          {/* The word stands before the control on screen, where it does not crowd out the amount. */}
          {chosen ? <><span className="sr-only">under </span>{chosen.label}</> : undefined}
        </SelectValue>
      </SelectTrigger>
      <SelectContent className="max-h-72">
        <SelectItem value={ANY}>{anyLabel}</SelectItem>
        {options.map((option) => (
          // Typing finds an option by its amount, not by the word before it.
          <SelectItem key={option.value} value={option.value} textValue={option.label}>
            {under ? `under ${option.label}` : option.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

const YEARS_ASC = [...AVAILABLE_YEARS].reverse();
const YEAR_OPTIONS = YEARS_ASC.map((year) => ({ value: year, label: year }));

/** Year as a from/to range; writes the `year` list the API takes. */
export function YearRangeFilter({
  years,
  onChange,
}: {
  years: string[];
  onChange: (years: string[]) => void;
}) {
  const labelId = useId();
  const range = summarizeYearRange(years);
  const { first, last, from, to, remember } = useRangeChoice("year", years, range);

  const apply = (nextFrom: string, nextTo: string) => {
    if (nextFrom !== ANY && nextTo !== ANY && Number(nextFrom) > Number(nextTo)) {
      [nextFrom, nextTo] = [nextTo, nextFrom];
    }
    const next = nextFrom === ANY && nextTo === ANY
      ? []
      : yearsBetween(nextFrom === ANY ? first : nextFrom, nextTo === ANY ? last : nextTo);
    remember(next, nextFrom, nextTo);
    onChange(next);
  };

  return (
    <div role="group" aria-labelledby={labelId}>
      <div id={labelId} className="text-[13px] font-medium text-muted-foreground">
        Year
      </div>
      <div className="flex items-center gap-2">
        <RangeSelect
          label="Year from"
          value={from}
          options={YEAR_OPTIONS}
          anyLabel="Any"
          onChange={(value) => apply(value, to)}
        />
        <span className="text-sm text-muted-foreground" aria-hidden="true">
          to
        </span>
        <RangeSelect
          label="Year to"
          value={to}
          options={YEAR_OPTIONS}
          anyLabel="Any"
          onChange={(value) => apply(from, value)}
        />
      </div>
      {!range.contiguous ? (
        <p className="mt-1.5 text-xs text-muted-foreground">
          This link selects {years.length} separate years. Picking a range replaces them.
        </p>
      ) : null}
    </div>
  );
}

const COMPONENT_LABELS: Record<PriceField, string> = {
  transaction_price_total: "Total",
  transaction_price_cash: "Cash",
  transaction_price_stock: "Stock",
  transaction_price_assets: "Assets",
  transaction_price_rollover: "Rollover",
  transaction_price_buyer_owned: "Buyer-owned",
};

const money = (value: string) => (value === "0" ? "$0" : `$${value}`);
const LOWER_OPTIONS = TRANSACTION_PRICE_OPTIONS.map((bucket) => ({
  value: bucket,
  label: money(bucket.split(" - ")[0].replace("+", "")),
}));
const UPPER_OPTIONS = TRANSACTION_PRICE_OPTIONS.filter((bucket) => bucket.includes(" - ")).map(
  (bucket) => ({ value: bucket, label: money(bucket.split(" - ")[1]) }),
);

const firstFiltered = (filters: SearchQueryFilters) =>
  PRICE_FIELDS.find((field) => (filters[field]?.length ?? 0) > 0);

/**
 * Each measure keeps its own filters when the user changes the selector.
 * The API filters on value buckets, so the range maps to the buckets it spans.
 */
export function ValueRangeFilter({
  filters,
  onChange,
}: {
  filters: SearchQueryFilters;
  onChange: (field: PriceField, buckets: string[]) => void;
}) {
  const labelId = useId();
  const firstActive = firstFiltered(filters);
  const [component, setComponent] = useState<PriceField>(firstActive ?? "transaction_price_total");
  // A link or Back can set a filter after mount. Show it, unless the measure in view has its own.
  const [seenActive, setSeenActive] = useState(firstActive);
  if (firstActive !== seenActive) {
    setSeenActive(firstActive);
    if (firstActive && !filters[component]?.length) setComponent(firstActive);
  }
  const buckets = filters[component] ?? [];
  const range = summarizeBucketRange(buckets);
  const { first, last, from, to, remember } = useRangeChoice(component, buckets, range);
  // Both menus use bucket IDs. The same bucket gives two distinct bounds
  // (e.g. $100M and $250M), so it remains valid in both menus.
  const lowerOptions = to === ANY ? LOWER_OPTIONS : LOWER_OPTIONS.slice(0, TRANSACTION_PRICE_OPTIONS.indexOf(to) + 1);
  const upperOptions = from === ANY ? UPPER_OPTIONS : UPPER_OPTIONS.slice(TRANSACTION_PRICE_OPTIONS.indexOf(from));

  const apply = (nextFrom: string, nextTo: string) => {
    const next = nextFrom === ANY && nextTo === ANY
      ? []
      : bucketsBetween(nextFrom === ANY ? first : nextFrom, nextTo === ANY ? last : nextTo);
    remember(next, nextFrom, nextTo);
    // The user's own change must not move the selector.
    setSeenActive(firstFiltered({ ...filters, [component]: next }));
    onChange(component, next);
  };

  return (
    <div role="group" aria-labelledby={labelId}>
      <Select value={component} onValueChange={(value) => setComponent(value as PriceField)}>
        <SelectTrigger
          id={labelId}
          aria-label="Deal value component"
          className="h-10 w-fit gap-2 border-0 bg-transparent p-0 text-[13px] font-medium text-muted-foreground hover:text-primary lg:h-7"
        >
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {PRICE_FIELDS.map((field) => (
            <SelectItem key={field} value={field}>
              {field === "transaction_price_total" ? "Total deal value" : `${COMPONENT_LABELS[field]} value`}
              {filters[field]?.length ? (
                <span className="ml-2 inline-block size-1.5 rounded-full bg-vermilion align-middle">
                  <span className="sr-only">active</span>
                </span>
              ) : null}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      <div className="flex items-center gap-2">
        <RangeSelect
          label={`${COMPONENT_LABELS[component]} value from`}
          value={from}
          options={lowerOptions}
          anyLabel="Min"
          onChange={(value) => apply(value, to)}
        />
        {/* A bucket stops just before its upper limit. */}
        <span className="text-sm text-muted-foreground" aria-hidden="true">
          {to === ANY ? "to" : "to under"}
        </span>
        <RangeSelect
          label={`${COMPONENT_LABELS[component]} value to`}
          value={to}
          options={upperOptions}
          anyLabel="Max"
          under
          onChange={(value) => apply(from, value)}
        />
      </div>
      {!range.contiguous ? (
        <p className="mt-1.5 text-xs text-muted-foreground">
          This link selects separate value bands. Picking a range replaces them.
        </p>
      ) : null}
    </div>
  );
}
