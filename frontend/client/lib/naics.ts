/**
 * Display form for an industry value from agreement data, using the NAICS
 * label the API returns next to it (`target_industry_label`,
 * `acquirer_industry_label`, or `industry_labels[code]` from filter options).
 *
 * - Code with a label → "Label (code)". The code stays in the display because
 *   sector labels are not unique (31–33 are all "Manufacturing").
 * - No label → the value itself: a non-numeric value is already readable, and
 *   an unresolvable code is still more useful than nothing.
 * - Empty → null.
 */
export function formatIndustry(
  value: string | null | undefined,
  label: string | null | undefined,
): string | null {
  const trimmed = value?.trim();
  if (!trimmed) return null;
  const name = label?.trim();
  if (!name || name === trimmed) return trimmed;
  return `${name} (${trimmed})`;
}

/**
 * NAICS splits three sectors over several codes that share one label. The two
 * code lists have no content hint: 2017 and 2022 data divide retail differently.
 */
const SPLIT_SECTOR_HINTS: Partial<Record<string, string>> = {
  "31": "food, beverages, textiles, apparel",
  "32": "wood, paper, chemicals, plastics",
  "33": "metals, machinery, electronics, vehicles",
  "44": "codes starting with 44",
  "45": "codes starting with 45",
  "48": "codes starting with 48",
  "49": "codes starting with 49",
};

/** Like `formatIndustry`, for a filter choice, where the codes of a split sector stand side by side. */
export function formatIndustryOption(value: string, label: string | null | undefined): string {
  const name = label?.trim();
  const hint = SPLIT_SECTOR_HINTS[value.trim()];
  return formatIndustry(value, name && hint ? `${name}: ${hint}` : name) ?? value;
}
