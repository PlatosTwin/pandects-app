import { describe, expect, it } from "vitest";
import {
  aboutHtml,
  agreementDescription,
  agreementHtml,
  agreementTitle,
  formatCount,
  formatDay,
  formatMoney,
  parseParties,
  shortParty,
  yearHtml,
  type AgreementPageData,
} from "./agreement-page";
import * as utils from "./format-utils";

const deal = {
  agreement_uuid: "0fda38e0-7c88-50ad-ae06-b69ce29d868e",
  target: "Splunk Inc.",
  acquirer: "Cisco Systems, Inc.",
  filing_date: "2023-09-21",
  announce_date: "2023-09-21",
  deal_type: "merger",
  transaction_price_total: 28e9,
};
const page = {
  ...deal,
  url: "https://www.sec.gov/x.htm",
  counsel: { target: ["Skadden", "Other LLP"], acquirer: [] },
  opening: ["This Agreement"],
  outline: [{ title: "ARTICLE I", sections: [{ section_uuid: "s", title: "1.1 The Merger" }] }],
  related: [{ ...deal, agreement_uuid: "r", target: "BroadSoft, Inc. /Voice Business/" }],
  indexable: true,
  modified_date: "2026-11-02",
} as unknown as AgreementPageData;

describe("agreement page", () => {
  it("formats values as the rest of the site does, without Intl", () => {
    for (const value of [0, 999, 1000, 1234, 12_340, 999_999, 1e6, 5.55e6, 28e9, 4.866e9, 101.4e6, 1.2345e12, 1.005e9, 1.015e9, 2.675e9, 16.45e6, 5.305e6]) {
      expect(formatMoney(value), String(value)).toBe(utils.formatCompactCurrencyValue(value));
      expect(formatCount(value)).toBe(utils.formatCount(value));
    }
    for (const day of ["2023-09-21", "2000-01-02", "2026-12-31"]) {
      expect(formatDay(day)).toBe(utils.formatDateValue(day));
    }
  });

  it.each([
    ["Splunk Inc.", "Splunk"],
    ["Cisco Systems, Inc.", "Cisco Systems"],
    ["Hu-Friedy Mfg. Co., LLC", "Hu-Friedy Mfg."],
    ["Calavo Growers, Inc. /RFG Business/", "Calavo Growers"],
    ["Crown Holdings, Inc.; Crown Cork GmbH /Tinplate; Steel Business/", "Crown Holdings and others"],
    ["TPG Partners VIII, L.P.", "TPG Partners VIII"],
    ["Business Objects S.A.", "Business Objects"],
    ["ICON plc", "ICON"],
    ["Clayton, Dubilier & Rice Fund XI, L.P.", "Clayton, Dubilier & Rice Fund XI"],
    ["Tiffany & Co.", "Tiffany & Co."],
    ["GE Co.", "GE Co."],
    ["", ""],
    [null, ""],
  ])("shortens %s", (field, short) => {
    expect(shortParty(field)).toBe(short);
  });

  it("keeps the business that was sold apart from the names", () => {
    expect(parseParties("A, Inc.; B LLC /Stone; Tile Business/")).toEqual({
      names: ["A, Inc.", "B LLC"],
      business: "Stone; Tile Business",
    });
  });

  it("names the deal in the title and description", () => {
    expect(agreementTitle(deal)).toBe("Splunk / Cisco Systems merger agreement (2023) | Pandects");
    expect(agreementTitle({ ...deal, deal_type: null, filing_date: null })).toBe(
      "Splunk / Cisco Systems acquisition agreement | Pandects",
    );
    expect(agreementTitle({ ...deal, target: null, acquirer: null })).toBe("Agreement viewer | Pandects");
    expect(agreementDescription(page)).toBe(
      "Merger agreement between Splunk Inc. and Cisco Systems, Inc., filed with the SEC on Sep 21, 2023. " +
      "Value: $28B. Counsel: Skadden and others for the target. Contents, deal details, and the SEC filing.",
    );
  });

  it("names every party in the heading and the details, with the business in brackets", () => {
    const sold = {
      ...page,
      target: "West Corp. /Call Center Business/",
      acquirer: "Alorica Inc.; Alorica Canada Ltd. ",
    };
    const html = agreementHtml(sold);
    expect(html).toContain("<h1>West Corp. (Call Center Business) / Alorica Inc.; Alorica Canada Ltd. <span>");
    expect(html).toContain("<dt>Target</dt><dd>West Corp. (Call Center Business)</dd>");
    expect(html).toContain("<dt>Acquirer</dt><dd>Alorica Inc.; Alorica Canada Ltd.</dd>");
    expect(html).not.toContain(" /Call");

    const unnamed = agreementHtml({ ...page, target: "", acquirer: null });
    expect(unnamed).toContain("<h1>Agreement <span>");
    expect(unnamed).not.toMatch(/<dt>(Target|Acquirer)<\/dt>/);
  });

  it("escapes every value from the data", () => {
    const bad = '<img src=x onerror="x">';
    const hostile = {
      ...page, target: bad, acquirer: bad, url: `https://x/"><script>`, opening: [bad],
      counsel: { target: [bad], acquirer: [bad] }, target_industry_label: bad,
      outline: [{ title: bad, sections: [{ section_uuid: null, title: bad }] }],
      related: [{ ...deal, target: bad, agreement_uuid: '"><script>' }],
    } as unknown as AgreementPageData;
    const html = agreementHtml(hostile) + yearHtml({ year: 2023, years: [], results: [{ ...page, ...hostile.related[0] }] });
    expect(html).not.toMatch(/<img|<script/);
    expect(html).toContain("&lt;img src=x onerror=&quot;x&quot;&gt;");
  });

  it("keeps the facts of the served page in the section the reader shows", () => {
    const about = aboutHtml(page);
    expect(agreementHtml(page)).toContain(about);
    for (const fact of ["Skadden; Other LLP", "$28B", "Splunk Inc.", 'href="/agreements/r"', "BroadSoft, Inc. (Voice Business)", 'href="/agreements/year/2023"']) {
      expect(about).toContain(fact);
    }
    expect(about).not.toContain("Acquirer counsel");
  });

  it("groups a year by month and marks it in the list of years", () => {
    const results = ["2023-12-29", "2023-12-01", "2023-02-03"].map((filing_date) => ({ ...page, filing_date }));
    const html = yearHtml({ year: 2023, years: [{ year: 2024, count: 1 }, { year: 2023, count: 3 }], results });
    expect([...html.matchAll(/<h2>(.*?)<\/h2>/g)].map((match) => match[1])).toEqual(["December 2023", "February 2023"]);
    expect(html).toContain('<span aria-current="page">2023</span>');
    expect(html).toContain('<a href="/agreements/year/2024">2024</a>');
  });
});
