import fs from "node:fs";
import { parse } from "yaml";
import index from "../client/data/agreement-index.json" with { type: "json" };
import dumps from "./published-dumps.json" with { type: "json" };

const { releases } = parse(fs.readFileSync(new URL("../../bulk/changelog/changelog.yml", import.meta.url), "utf8"));

// Google Dataset Search reads this from the served page. It is added in the
// build, because the release facts are known there and a browser has no use
// for them.
export function withDataset(seo, exampleCsv) {
  const origin = new URL(seo.canonical).origin;
  // The example file keeps its own release when a newer one is out.
  const exampleRelease = exampleCsv.match(/\d{4}-\d{2}-\d{2}/)[0];
  const data = JSON.parse(seo.jsonLd);
  const page = data["@graph"].find((node) => node["@id"] === `${seo.canonical}#webpage`);
  const id = `${seo.canonical}#dataset`;
  page.mainEntity = { "@id": id };
  data["@graph"].push({
    "@type": "Dataset",
    "@id": id,
    name: "Pandects M&A Agreement Dataset",
    description:
      `A free database of ${index.summary.processed_agreements.toLocaleString("en-US")} merger and acquisition agreements filed as SEC EDGAR exhibits since 2000. ` +
      "It holds the text of each agreement, split into articles and sections, with the parties, filing and announcement dates, transaction price, consideration, industry, and legal counsel. " +
      "Clause labels cover part of the agreements. The full database is a MariaDB SQL dump with a SHA-256 checksum. A CSV example shows the deal facts for a small set of agreements.",
    url: seo.canonical,
    mainEntityOfPage: { "@id": page["@id"] },
    keywords: ["merger agreements", "acquisition agreements", "M&A", "SEC EDGAR"],
    license: `${origin}/license/data`,
    creator: { "@id": `${origin}/#organization` },
    publisher: { "@id": `${origin}/#organization` },
    citation: "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6653778",
    isBasedOn: "https://www.sec.gov/edgar/search/",
    isAccessibleForFree: true,
    temporalCoverage: "2000/..",
    version: releases[0].version,
    dateModified: dumps[0].timestamp.slice(7, 17),
    variableMeasured: [
      "Target",
      "Acquirer",
      "Filing date",
      "Announcement date",
      "Closing date",
      "Transaction price",
      "Consideration",
      "Target industry",
      "Acquirer industry",
      "Legal counsel",
      "Clause type",
    ],
    distribution: [
      {
        "@type": "DataDownload",
        name: "Full database, MariaDB SQL dump (gzip)",
        encodingFormat: "application/gzip",
        contentUrl: `https://bulk.pandects.org/dumps/${dumps[0].timestamp}.sql.gz`,
      },
      {
        "@type": "DataDownload",
        name: `Example: deal facts for a small set of agreements, ${exampleRelease} release (CSV)`,
        encodingFormat: "text/csv",
        contentUrl: `${origin}${exampleCsv}`,
      },
    ],
  });
  return { ...seo, jsonLd: JSON.stringify(data) };
}
