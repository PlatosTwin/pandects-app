import type { Agreement } from "@shared/agreement";
import {
  formatBooleanValue,
  formatCompactCurrencyValue,
  formatDateValue,
  formatEnumValue,
  formatTextValue,
} from "@/lib/format-utils";
import { sourcesFor } from "@/lib/deal-sources";
import { formatIndustry } from "@/lib/naics";
import type { ReaderDetailItem } from "./ReaderDetails";
import { PE_LABELS } from "@/lib/private-equity";

const PRICE_FIELDS = [
  "transaction_price_total",
  "transaction_price_cash",
  "transaction_price_stock",
  "transaction_price_assets",
  "transaction_price_rollover",
  "transaction_price_buyer_owned",
] as const;

/** Every metadata field, for the Deal details panel. */
export function dealMetadata(agreement: Agreement): ReaderDetailItem[] {
  // A source can outlive a value that was later cleared.
  const sources = (...fields: (keyof Agreement)[]) =>
    sourcesFor(agreement.sources, fields.filter((field) => agreement[field] != null));
  const targetIndustryDisplay = formatIndustry(
    agreement.target_industry,
    agreement.target_industry_label,
  );
  const acquirerIndustryDisplay = formatIndustry(
    agreement.acquirer_industry,
    agreement.acquirer_industry_label,
  );
  return [
    { label: "Target", value: formatTextValue(agreement.target) },
    { label: "Acquirer", value: formatTextValue(agreement.acquirer) },
    { label: "Filed", value: formatDateValue(agreement.filing_date) },
    { label: "Announced", value: formatDateValue(agreement.announce_date), sources: sources("announce_date") },
    { label: "Closed", value: formatDateValue(agreement.close_date), sources: sources("close_date") },
    { label: "Deal type", value: formatEnumValue(agreement.deal_type), sources: sources("deal_type") },
    { label: "Status", value: formatEnumValue(agreement.deal_status), sources: sources("deal_status") },
    { label: "Attitude", value: formatEnumValue(agreement.attitude), sources: sources("attitude") },
    { label: "Purpose", value: formatEnumValue(agreement.purpose), sources: sources("purpose") },
    { label: "Consideration", value: formatEnumValue(agreement.transaction_consideration), sources: sources("transaction_consideration") },
    { label: "Value", value: formatCompactCurrencyValue(agreement.transaction_price_total), sources: agreement.transaction_price_total == null ? [] : sources(...PRICE_FIELDS) },
    { label: "Target industry", value: formatTextValue(targetIndustryDisplay), sources: sources("target_industry") },
    { label: "Acquirer industry", value: formatTextValue(acquirerIndustryDisplay), sources: sources("acquirer_industry") },
    { label: PE_LABELS.target_pe, value: formatBooleanValue(agreement.target_pe), sources: sources("target_pe") },
    { label: PE_LABELS.acquirer_pe, value: formatBooleanValue(agreement.acquirer_pe), sources: sources("acquirer_pe") },
  ];
}

/** The few known facts shown in one line above the text; unknown ones are left out. */
export function dealFacts(
  agreement: Agreement,
): Array<{ key: string; label: string; value: string }> {
  const facts: Array<{ key: string; label: string; value: string }> = [];
  if (agreement.year) facts.push({ key: "year", label: "Year", value: String(agreement.year) });
  if (agreement.transaction_price_total !== null) {
    facts.push({
      key: "value",
      label: "Value",
      value: formatCompactCurrencyValue(agreement.transaction_price_total),
    });
  }
  if (agreement.deal_type) {
    facts.push({ key: "type", label: "Deal type", value: formatEnumValue(agreement.deal_type) });
  }
  if (agreement.deal_status) {
    facts.push({ key: "status", label: "Status", value: formatEnumValue(agreement.deal_status) });
  }
  if (agreement.filing_date) {
    facts.push({
      key: "filed",
      label: "Filed",
      value: `Filed ${formatDateValue(agreement.filing_date)}`,
    });
  }
  return facts;
}
