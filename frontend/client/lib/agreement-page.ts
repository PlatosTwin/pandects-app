/**
 * The HTML, title and structured data of an agreement's page and of the list
 * of a filing year. nginx builds the served page with this file (see
 * `nginx/pages.ts`), and the browser uses the same functions, so a crawler and
 * a visitor get the same content.
 *
 * nginx runs this in QuickJS, which has no `Intl` and no DOM.
 */
import type { components } from "@shared/api.gen";

export type AgreementPageData = components["schemas"]["AgreementPageResponse"];
export type AgreementYearData = Required<components["schemas"]["AgreementPagesResponse"]>;
type AgreementLink = components["schemas"]["AgreementPageLink"];
type Named = Pick<AgreementLink, "target" | "acquirer" | "deal_type" | "filing_date">;

const MONTHS = [
  "January", "February", "March", "April", "May", "June", "July",
  "August", "September", "October", "November", "December",
];

const AGREEMENT_KIND: Record<string, string> = {
  merger: "merger agreement",
  tender_offer: "merger agreement",
  stock_acquisition: "stock purchase agreement",
  asset_acquisition: "asset purchase agreement",
  membership_interest_purchase: "membership interest purchase agreement",
};

/** Markup that is already safe to put in a page. Everything else is escaped. */
class Html {
  readonly value: string;
  constructor(value: string) {
    this.value = value;
  }
}
type Part = Html | string | number | null | undefined | false | Part[];

export function escapeHtml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function render(part: Part): string {
  if (part === null || part === undefined || part === false) return "";
  if (Array.isArray(part)) return part.map(render).join("");
  return part instanceof Html ? part.value : escapeHtml(String(part));
}

function html(strings: TemplateStringsArray, ...parts: Part[]): Html {
  return new Html(strings.reduce((page, text, index) => page + render(parts[index - 1]) + text));
}

export function formatCount(value: number): string {
  return String(Math.round(value)).replace(/\B(?=(\d{3})+$)/g, ",");
}

/** "2023-09-21" as "Sep 21, 2023", like `formatDateValue`. */
export function formatDay(value: string): string {
  const [year, month, day] = value.slice(0, 10).split("-");
  return `${MONTHS[Number(month) - 1].slice(0, 3)} ${day}, ${year}`;
}

/** 28000000000 as "$28B", like `formatCompactCurrencyValue`. */
export function formatMoney(value: number): string {
  for (const [unit, suffix] of [[1e9, "B"], [1e6, "M"], [1e3, "K"]] as const) {
    if (value < unit) continue;
    const scaled = value / unit;
    const digits = scaled >= 100 ? 0 : scaled >= 10 ? 1 : 2;
    // Rounds in decimal, as Intl does. `toFixed` rounds the binary value, so halves differ.
    const rounded = Number(`${Math.round(Number(`${scaled}e${digits}`))}e-${digits}`);
    const [whole, decimals] = String(rounded).split(".");
    return `$${formatCount(Number(whole))}${decimals ? `.${decimals}` : ""}${suffix}`;
  }
  return `$${formatCount(value)}`;
}

function formatEnum(value: string): string {
  return value.split("_").map((word) => word.charAt(0).toUpperCase() + word.slice(1)).join(" ");
}

/**
 * The parties in one field. A field holds one or more names, and can end with
 * the part of the business that was sold: "A, Inc.; B LLC /Stone Business/".
 */
export function parseParties(field: string): { names: string[]; business: string | null } {
  const business = field.match(/\s\/(.+)\/\s*$/);
  const names = (business ? field.slice(0, business.index) : field)
    .split(";")
    .map((name) => name.trim())
    .filter(Boolean);
  return { names, business: business?.[1].trim() ?? null };
}

/** A party field with every name: "A; B (Stone Business)". */
export function partyText(field: string | null | undefined): string {
  const { names, business } = parseParties(field ?? "");
  return [names.join("; "), business && `(${business})`].filter(Boolean).join(" ");
}

const LEGAL_FORM =
  /,?\s+(?:Inc|Incorporated|Corp|Corporation|Co|Company|Ltd|Limited|LLC|L\.L\.C|LP|L\.P|LLP|PLC|N\.?V|S\.?A|A\.?G|B\.?V|GmbH|SE|A\/S)\.?$/i;

/** A party field as people write it: "Calavo Growers", "Crown Holdings and others". */
export function shortParty(field: string | null | undefined): string {
  const { names } = parseParties(field ?? "");
  const [first = ""] = names;
  let name = first;
  // "Hu-Friedy Mfg. Co., LLC" ends with two legal forms.
  for (let turn = 0; turn < 2; turn += 1) {
    const cut = name.replace(LEGAL_FORM, "");
    if (cut.length < 3 || /(?:^|\s)(?:and|&|of)$/i.test(cut)) break;
    name = cut;
  }
  return names.length > 1 ? `${name} and others` : name;
}

function agreementKind(dealType: string | null): string {
  return AGREEMENT_KIND[dealType ?? ""] ?? "acquisition agreement";
}

function yearOf({ filing_date }: Pick<AgreementLink, "filing_date">): string {
  return filing_date?.slice(0, 4) ?? "";
}

function dealName(deal: Pick<Named, "target" | "acquirer">): string {
  return [shortParty(deal.target), shortParty(deal.acquirer)].filter(Boolean).join(" / ");
}

export function agreementTitle(deal: Named): string {
  const name = dealName(deal);
  if (!name) return "Agreement viewer | Pandects";
  const year = yearOf(deal);
  return `${name} ${agreementKind(deal.deal_type)}${year && ` (${year})`} | Pandects`;
}

export function agreementDescription(page: AgreementPageData): string {
  const kind = agreementKind(page.deal_type);
  const parties = [page.target, page.acquirer].map((field) => {
    const { names } = parseParties(field ?? "");
    return names.length > 1 ? shortParty(field) : names[0];
  }).filter(Boolean);
  const counsel = ([["target", page.counsel.target], ["acquirer", page.counsel.acquirer]] as const)
    .filter(([, firms]) => firms.length > 0)
    .map(([side, firms]) => `${firms[0]}${firms.length > 1 ? " and others" : ""} for the ${side}`);
  return [
    `${kind.charAt(0).toUpperCase()}${kind.slice(1)}${parties.length === 2 ? ` between ${parties.join(" and ")}` : ""}${
      page.filing_date ? `, filed with the SEC on ${formatDay(page.filing_date)}` : ""}.`,
    page.transaction_price_total ? `Value: ${formatMoney(page.transaction_price_total)}.` : "",
    counsel.length > 0 ? `Counsel: ${counsel.join(", ")}.` : "",
    "Contents, deal details, and the SEC filing.",
  ].filter(Boolean).join(" ");
}

/** Name, value, and price of the deals in a list, one row each. */
function dealRow(deal: AgreementLink): Html {
  const name = [deal.target, deal.acquirer]
    .map((field) => {
      const { names, business } = parseParties(field ?? "");
      return names.length === 0 ? "" : `${names[0]}${names.length > 1 ? " and others" : ""}${business ? ` (${business})` : ""}`;
    })
    .filter(Boolean);
  const facts = [
    deal.filing_date && formatDay(deal.filing_date),
    deal.deal_type && formatEnum(deal.deal_type),
    deal.transaction_price_total && formatMoney(deal.transaction_price_total),
  ].filter(Boolean).join(" · ");
  return html`<li><a href="/agreements/${deal.agreement_uuid}">${name.length ? name.join(" / ") : "Agreement"}</a> <span>${facts}</span></li>`;
}

/** Deal details, counsel, and related agreements. It follows the agreement in the reader. */
export function aboutHtml(page: AgreementPageData): string {
  const year = yearOf(page);
  const industry = (code: string | null, label: string | null | undefined) => label || code;
  const facts: Array<[string, string | null | undefined | false | 0]> = [
    ["Target", partyText(page.target)],
    ["Acquirer", partyText(page.acquirer)],
    ["Target counsel", page.counsel.target.join("; ")],
    ["Acquirer counsel", page.counsel.acquirer.join("; ")],
    ["Announced", page.announce_date && formatDay(page.announce_date)],
    ["Filed", page.filing_date && formatDay(page.filing_date)],
    ["Closed", page.close_date && formatDay(page.close_date)],
    ["Status", page.deal_status && formatEnum(page.deal_status)],
    ["Deal type", page.deal_type && formatEnum(page.deal_type)],
    ["Value", page.transaction_price_total && formatMoney(page.transaction_price_total)],
    ["Consideration", page.transaction_consideration && formatEnum(page.transaction_consideration)],
    ["Target industry", industry(page.target_industry, page.target_industry_label)],
    ["Acquirer industry", industry(page.acquirer_industry, page.acquirer_industry_label)],
  ];
  return html`<section class="agreement-about" aria-labelledby="agreement-about-title">
<h2 id="agreement-about-title">About this agreement</h2>
<dl>${facts.filter(([, value]) => value).map(([label, value]) => html`<div><dt>${label}</dt><dd>${value}</dd></div>`)}</dl>
${page.related.length > 0 && html`<h2>Related agreements</h2>
<ul class="agreement-list">${page.related.map(dealRow)}</ul>`}
${year && html`<p><a href="/agreements/year/${year}">Agreements filed in ${year}</a></p>`}
</section>`.value;
}

/** The whole page before the reader loads. */
export function agreementHtml(page: AgreementPageData): string {
  const parties = [page.target, page.acquirer].map(partyText).filter(Boolean);
  const facts = [
    page.transaction_price_total && formatMoney(page.transaction_price_total),
    page.deal_type && formatEnum(page.deal_type),
    page.deal_status && formatEnum(page.deal_status),
    page.filing_date && `Filed ${formatDay(page.filing_date)}`,
  ].filter(Boolean).join(" · ");
  return html`<div class="agreement-page" data-path="/agreements/${page.agreement_uuid}">
<header><h1>${parties.join(" / ") || "Agreement"} <span>${agreementKind(page.deal_type)}</span></h1></header>
<div class="agreement-columns">
<div class="agreement-main">
<p class="agreement-facts">${facts} <a href="${page.url}" rel="noopener">SEC filing</a></p>
<div class="agreement-opening">${page.opening.map((text) => html`<p>${text}</p>`)}</div>
</div>
${page.outline.length > 0 && html`<section class="agreement-outline" aria-labelledby="agreement-outline-title">
<h2 id="agreement-outline-title">Contents</h2>
<ol>${page.outline.map(({ title, sections }) => html`<li>${title}${sections.length > 0 && html`<ol>${
    sections.map((section) => section.title && html`<li>${section.title}</li>`)}</ol>`}</li>`)}</ol>
</section>`}
<div class="agreement-main">${new Html(aboutHtml(page))}</div>
</div>
</div>`.value;
}

export function yearTitle(year: number | string): string {
  return `M&A agreements filed in ${year} | Pandects`;
}

export function yearDescription({ year, results }: AgreementYearData): string {
  return `${formatCount(results.length)} merger and acquisition agreements filed with the SEC in ${year}, by month, with the parties, deal type, and price of each.`;
}

export function yearHtml({ year, years, results }: AgreementYearData): string {
  const months: Array<{ name: string; deals: AgreementLink[] }> = [];
  for (const deal of results) {
    const name = `${MONTHS[Number(deal.filing_date?.slice(5, 7)) - 1]} ${year}`;
    if (months.at(-1)?.name !== name) months.push({ name, deals: [] });
    months.at(-1)!.deals.push(deal);
  }
  return html`<div class="agreement-page agreement-year" data-path="/agreements/year/${year}">
<h1>M&amp;A agreements filed in ${year}</h1>
<p>${formatCount(results.length)} agreements filed with the SEC. One deal can have several agreements.</p>
<nav aria-label="Filing years"><ul>${years.map((entry) => html`<li>${entry.year === year
    ? html`<span aria-current="page">${entry.year}</span>`
    : html`<a href="/agreements/year/${entry.year}">${entry.year}</a>`}</li>`)}</ul></nav>
${months.map(({ name, deals }) => html`<h2>${name}</h2>
<ul class="agreement-list">${deals.map(dealRow)}</ul>`)}
</div>`.value;
}
