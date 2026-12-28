// Run with node scripts/sample-agreements.mjs while the API serves this release.
// Builds and tests use the checked-in CSV and never call the API.
import { realpathSync } from "node:fs";
import { mkdir, writeFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";
import dumps from "./published-dumps.json" with { type: "json" };

const edition = "public_2026-12-26_21-31-56";
const release = dumps.find(dump => dump.timestamp === edition);
const years = [2000, 2005, 2010, 2015, 2020, 2025];
const fields = [
  "agreement_uuid", "year", "filing_date", "target", "acquirer", "deal_type",
  "transaction_price_total", "transaction_consideration", "announce_date", "close_date",
  "deal_status", "target_type", "acquirer_type", "target_industry_label",
  "acquirer_industry_label", "form_type", "exhibit_type", "url",
];

function cell(value) {
  if (value === null) return "";
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  // Quoting alone cannot stop spreadsheet software evaluating formulas.
  if (typeof value !== "string" || /^[\s\p{Cf}]*[=+@\-＝＋＠－]|\p{Cc}/u.test(value)) {
    throw new Error("Unexpected or unsafe CSV field");
  }
  return /[",]/.test(value) ? `"${value.replaceAll('"', '""')}"` : value;
}

export async function sampleCsv(request = fetch) {
  const lines = [fields.join(",")];
  const seen = new Set();
  for (const year of years) {
    const response = await request(`https://api.pandects.org/v1/agreements?year=${year}&page_size=10`, {
      redirect: "error",
      signal: AbortSignal.timeout(20_000),
    });
    if (!response.ok) throw new Error(`Agreements for ${year} returned HTTP ${response.status}`);
    const { results, dump_version } = await response.json();
    if (!release || dump_version?.hash !== release.sha256 || results.length !== 10) {
      throw new Error(`Expected 10 agreements from ${edition} for ${year}`);
    }
    let previous = "";
    for (const row of results) {
      const id = row.agreement_uuid;
      if (row.year !== year || !row.filing_date?.startsWith(`${year}-`) || !row.target || !row.acquirer
        || !row.url?.startsWith("https://www.sec.gov/Archives/edgar/data/")
        || !id || seen.has(id) || id <= previous) {
        throw new Error(`Unexpected agreement or UUID order for ${year}`);
      }
      lines.push(fields.map(key => cell(row[key])).join(","));
      seen.add(id);
      previous = id;
    }
  }
  return lines.join("\n") + "\n";
}

if (process.argv[1] && import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href) {
  const csv = await sampleCsv();
  const dir = new URL("../public/sample/", import.meta.url);
  await mkdir(dir, { recursive: true });
  const file = `pandects-agreements-${edition.slice(7, 17)}.csv`;
  await writeFile(new URL(file, dir), csv);
  console.log(`Wrote public/sample/${file}`);
}
