import type { Agreement } from "@shared/agreement";
import {
  formatBooleanValue,
  formatCompactCurrencyValue,
  formatDateValue,
  formatEnumValue,
  formatTextValue,
} from "@/lib/format-utils";
import { sourcesFor, type DealSource } from "@/lib/deal-sources";
import { formatIndustry } from "@/lib/naics";
import type { ReaderDetailItem } from "./ReaderDetails";
import { PE_LABELS } from "@/lib/private-equity";

const PRICE_PARTS = [
  ["transaction_price_cash", "Cash"],
  ["transaction_price_stock", "Stock"],
  ["transaction_price_assets", "Assets"],
  ["transaction_price_rollover", "Rollover"],
  ["transaction_price_buyer_owned", "Buyer-owned"],
] as const;

/** Sources of the total and its parts. A source of a part names it, unless the part is the whole price. */
function priceSources(agreement: Agreement): DealSource[] {
  if (agreement.transaction_price_total == null) return [];
  const parts = PRICE_PARTS.filter(([field]) => agreement[field]);
  const found = sourcesFor(agreement.sources, ["transaction_price_total", ...parts.map(([field]) => field)]);
  const [whole] = parts;
  if (parts.length === 1 && Number(agreement[whole[0]]) >= agreement.transaction_price_total * 0.995) return found;
  return found.map((source) => {
    if (source.field === "transaction_price_total") return source;
    const same = (agreement.sources ?? []).filter(({ url, quote }) => url === source.url && quote === source.quote);
    const names = parts.filter(([field]) => same.some((other) => other.field === field)).map(([, name]) => name);
    return { ...source, part: names.join(", ") };
  });
}

/** Every metadata field, for the Deal details panel. */
export function dealMetadata(agreement: Agreement): ReaderDetailItem[] {
  // A source can outlive a value that was later cleared.
  const sources = (field: keyof Agreement) =>
    agreement[field] == null ? [] : sourcesFor(agreement.sources, [field]);
  const targetIndustryDisplay = formatIndustry(
    agreement.target_industry,
    agreement.target_industry_label,
  );
  const acquirerIndustryDisplay = formatIndustry(
    agreement.acquirer_industry,
    agreement.acquirer_industry_label,
  );
  return [
    { label: "Target", value: formatTextValue(agreement.target), entity: "company" },
    { label: "Acquirer", value: formatTextValue(agreement.acquirer), entity: "company" },
    { label: "Filed", value: formatDateValue(agreement.filing_date) },
    { label: "Announced", value: formatDateValue(agreement.announce_date), sources: sources("announce_date") },
    { label: "Closed", value: formatDateValue(agreement.close_date), sources: sources("close_date") },
    { label: "Deal type", value: formatEnumValue(agreement.deal_type), sources: sources("deal_type") },
    { label: "Status", value: formatEnumValue(agreement.deal_status), sources: sources("deal_status") },
    { label: "Attitude", value: formatEnumValue(agreement.attitude), sources: sources("attitude") },
    { label: "Purpose", value: formatEnumValue(agreement.purpose), sources: sources("purpose") },
    { label: "Consideration", value: formatEnumValue(agreement.transaction_consideration), sources: sources("transaction_consideration") },
    { label: "Value", value: formatCompactCurrencyValue(agreement.transaction_price_total), sources: priceSources(agreement) },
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
