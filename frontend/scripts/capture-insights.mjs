// Called by the production restore. Keep this runnable without node_modules.
import assert from "node:assert/strict";
import { realpathSync } from "node:fs";
import { mkdir, writeFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";
import dumps from "./published-dumps.json" with { type: "json" };
import { exampleFigures, StaleApiRelease } from "./example-agreement-counts.mjs";

const { sha256, timestamp } = dumps[0];

function rankings({ annual, top_by_count }) {
  assert(top_by_count.length > 0 && annual.length > 0, "Missing counsel rankings");
  const rows = top_by_count.map(({ counsel, deal_count, total_transaction_value }, i) => {
    assert(counsel.trim() && Number.isSafeInteger(deal_count) && deal_count > 0
      && Number.isFinite(total_transaction_value), "Invalid counsel ranking");
    assert(!i || top_by_count[i - 1].deal_count >= deal_count, "Unsorted counsel rankings");
    return { counsel, deal_count, total_transaction_value };
  });
  const years = annual.map(({ year }) => year).sort((a, b) => b - a).slice(0, 5);
  return { years, top_by_count: rows };
}

function readCount(row, field) {
  assert(Number.isSafeInteger(row[field]) && row[field] >= 0, `Invalid ${field}`);
  return row[field];
}

function total(rows, field = "count") {
  return rows.reduce((sum, row) => sum + readCount(row, field), 0);
}

function byYear(rows, field = "count") {
  const years = new Map();
  for (const row of rows) {
    assert(Number.isInteger(row.year), "Missing filing year");
    years.set(row.year, (years.get(row.year) ?? 0) + readCount(row, field));
  }
  return years;
}

function checkReports(counts, summary, status, dealTypes, { ownership, industries }) {
  const count = counts.agreement_index_summary;
  assert.equal(summary.processed_agreements, count);
  // The release includes raw rows, then a latest-XML index. The API counts
  // only eligible agreements. Publish and restore check that exact subset.
  const indexed = readCount(counts, "latest_sections_search");
  assert(readCount(summary, "sections") <= indexed && indexed <= counts.sections,
    "Inconsistent section totals");
  assert.equal(status.latest_filing_date, summary.latest_filing_date);
  assert(status.years.every(row => ["gray", "red", "yellow", "green"].includes(row.color)));
  assert.equal(status.years.length, counts.agreement_status_summary, "Missing status rows");
  assert.equal(dealTypes.years.length, counts.agreement_deal_type_summary, "Missing deal type rows");

  // Pairings include every processed agreement, even with no filing year or
  // ownership category. Annual industry and deal type totals omit undated rows.
  assert.equal(total(industries.pairings, "deal_count"), count, "Inconsistent all-time industry count");
  const annual = byYear(dealTypes.years);
  assert.deepEqual(byYear(industries.target_industries_by_year, "deal_count"), annual,
    "Inconsistent totals by filing year");
  // Verified XML can be searchable before the last processing stage finishes.
  const complete = byYear(status.years.filter(row => row.color === "green"));
  const ingested = byYear(status.years);
  for (const year of new Set([...annual.keys(), ...ingested.keys()])) {
    const searchable = annual.get(year) ?? 0;
    assert((complete.get(year) ?? 0) <= searchable && searchable <= (ingested.get(year) ?? 0),
      `Inconsistent totals for processed agreements in ${year}`);
  }
  const undated = count - total(dealTypes.years);
  assert(undated >= 0 && readCount(summary, "agreements") - total(status.years) >= undated,
    "Inconsistent totals for undated agreements");
  const coverage = status.metadata_field_coverage.find(row => row.field === "target_type");
  assert.equal(coverage?.processed_eligible_agreements, count, "Missing target coverage");
  assert.equal(coverage.ingested_eligible_agreements, summary.agreements);
  checkOwnership(counts, coverage, ownership, annual, undated);
}

function checkOwnership(counts, coverage, ownership, annual, undated) {
  // The matrix includes undated agreements. PE-backed targets can be classified
  // even without target_type, so field coverage sets a lower bound.
  const count = counts.agreement_index_summary;
  const matrix = ownership.buyer_type_matrix;
  assert.equal(matrix.length, 8, "Incomplete buyer matrix");
  const classified = total(matrix, "deal_count");
  assert(readCount(coverage, "processed_covered_agreements") <= classified && classified <= count,
    "Inconsistent classified target count");
  assert.equal(matrix.filter(row => row.deal_count > 0).length, counts.agreement_buyer_type_matrix_summary,
    "Missing buyer type rows");

  const mix = ownership.mix_by_year;
  const sizes = ownership.deal_size_by_year;
  assert.equal(new Set(mix.map(row => row.year)).size, mix.length, "Duplicate ownership year");
  assert.deepEqual(sizes.map(row => row.year), mix.map(row => row.year));
  let dated = 0;
  let groups = 0;
  for (const bucket of ["public", "private"]) {
    const field = `${bucket}_deal_count`;
    assert.deepEqual(sizes.map(row => row[field]), mix.map(row => row[field]), "Inconsistent deal size counts");
    const subtotal = total(mix, field);
    const buyers = matrix.filter(row => row.target_bucket === bucket);
    assert.deepEqual(buyers.map(row => row.buyer_bucket).sort(),
      ["other", "private_equity", "private_strategic", "public_buyer"], "Incomplete buyer matrix");
    assert(subtotal <= total(buyers, "deal_count"), `Missing ${bucket} targets in buyer matrix`);
    dated += subtotal;
    groups += mix.filter(row => row[field] > 0).length;
  }
  // The API combines public and private rows into a single row per year.
  assert.equal(groups, counts.agreement_ownership_mix_summary, "Missing ownership rows");
  assert.equal(groups, counts.agreement_ownership_deal_size_summary, "Missing deal size rows");
  assert(classified - dated <= undated, "Missing dated ownership counts");
  for (const row of mix) {
    assert(row.public_deal_count + row.private_deal_count <= annual.get(row.year),
      `Inconsistent totals in ${row.year}`);
  }
}

export async function capture(request = fetch) {
  // The publisher verified this public changelog against the local YAML. Pin
  // it to this checkout before trusting its totals, even on a manual retry.
  const changelog = await request("https://bulk.pandects.org/dumps/changelog.json", {
    signal: AbortSignal.timeout(20_000), redirect: "error",
  });
  assert(changelog.ok, `Public changelog returned HTTP ${changelog.status}`);
  const [release] = (await changelog.json()).releases;
  assert.match(sha256, /^[a-f0-9]{64}$/);
  assert.equal(release.dump_key, `dumps/${timestamp}.sql.gz`, "Wrong dump in public changelog");
  assert.equal(release.dump_sha256, sha256, "Wrong release in public changelog");
  const { agreement_index_summary: count, sections } = release.stats.row_counts;
  assert([count, sections].every(n => Number.isSafeInteger(n) && n >= 0), "Invalid release totals");

  async function read(endpoint) {
    const response = await request(`https://api.pandects.org/v1/${endpoint}`, {
      signal: AbortSignal.timeout(45_000), redirect: "error",
    });
    assert(response.ok, `${endpoint} returned HTTP ${response.status}`);
    if (response.headers.get("X-Pandects-Dump-Hash") !== sha256) {
      throw new StaleApiRelease(`Wrong release at ${endpoint}`);
    }
    return response.json();
  }
  const [summary, status, dealTypes, trends, counsel, taxonomy] = await Promise.all([
    read("agreements-summary"), read("agreements-status-summary"), read("agreements-deal-types-summary"),
    read("agreement-trends"), read("counsel-leaderboards"), read("taxonomy"),
  ]);
  checkReports(release.stats.row_counts, summary, status, dealTypes, trends);
  assert(Object.keys(taxonomy).length > 0, "Missing taxonomy");
  return {
    "agreement-index": { sha256, summary, status, dealTypes },
    ownership: { sha256, ownership: trends.ownership },
    leaderboards: { sha256, buy_side: rankings(counsel.buy_side), sell_side: rankings(counsel.sell_side) },
    taxonomy: { sha256, taxonomy },
  };
}

async function writeFigures() {
  // Fetch everything before writing. A retry needs an unchanged data folder.
  const files = { ...await capture(), "example-agreement-counts": await exampleFigures() };
  const dir = new URL("../client/data/", import.meta.url);
  await mkdir(dir, { recursive: true });
  for (const [name, data] of Object.entries(files)) {
    await writeFile(new URL(`${name}.json`, dir), JSON.stringify(data, null, 2) + "\n");
    console.log(`Wrote client/data/${name}.json for ${dumps[0].timestamp}`);
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href) {
  try {
    await writeFigures();
  } catch (error) {
    if (!(error instanceof StaleApiRelease)) throw error;
    console.error(error.message);
    process.exitCode = 75; // Ask the restore script to wait for the API version cache.
  }
}
