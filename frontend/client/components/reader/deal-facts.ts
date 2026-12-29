import type { Agreement } from "@shared/agreement";
import {
  formatBooleanValue,
  formatCompactCurrencyValue,
  formatDateValue,
  formatEnumValue,
  formatTextValue,
} from "@/lib/format-utils";
import { formatIndustry } from "@/lib/naics";
import { PE_LABELS } from "@/lib/private-equity";

/** Every metadata field, for the Deal details panel. */
export function dealMetadata(agreement: Agreement): Array<{ label: string; value: string }> {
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
    { label: "Announced", value: formatDateValue(agreement.announce_date) },
    { label: "Closed", value: formatDateValue(agreement.close_date) },
    { label: "Deal type", value: formatEnumValue(agreement.deal_type) },
    { label: "Status", value: formatEnumValue(agreement.deal_status) },
    { label: "Attitude", value: formatEnumValue(agreement.attitude) },
    { label: "Purpose", value: formatEnumValue(agreement.purpose) },
    { label: "Consideration", value: formatEnumValue(agreement.transaction_consideration) },
    { label: "Value", value: formatCompactCurrencyValue(agreement.transaction_price_total) },
    { label: "Target industry", value: formatTextValue(targetIndustryDisplay) },
    { label: "Acquirer industry", value: formatTextValue(acquirerIndustryDisplay) },
    { label: PE_LABELS.target_pe, value: formatBooleanValue(agreement.target_pe) },
    { label: PE_LABELS.acquirer_pe, value: formatBooleanValue(agreement.acquirer_pe) },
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
