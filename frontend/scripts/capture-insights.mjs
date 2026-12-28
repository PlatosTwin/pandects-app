// Called by the production restore. Keep this runnable without node_modules.
import assert from "node:assert/strict";
import { realpathSync } from "node:fs";
import { mkdir, writeFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";
import dumps from "./published-dumps.json" with { type: "json" };

const { sha256, timestamp } = dumps[0];

class StaleApiRelease extends Error {}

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

function total(rows, field = "count") {
  return rows.reduce((sum, row) => {
    assert(Number.isSafeInteger(row[field]) && row[field] >= 0, `Invalid ${field}`);
    return sum + row[field];
  }, 0);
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
  const [summary, status, dealTypes, { ownership }, counsel] = await Promise.all([
    read("agreements-summary"), read("agreements-status-summary"), read("agreements-deal-types-summary"),
    read("agreement-trends"), read("counsel-leaderboards"),
  ]);
  assert.equal(summary.processed_agreements, count);
  assert.equal(summary.sections, sections);
  assert.equal(status.latest_filing_date, summary.latest_filing_date);
  assert(status.years.every(row => ["gray", "red", "yellow", "green"].includes(row.color)));
  assert.equal(total(status.years), summary.agreements);
  assert.equal(total(status.years.filter(row => row.color === "green")), count);
  assert.equal(total(dealTypes.years), count);
  assert.equal(total(ownership.buyer_type_matrix, "deal_count"), count);
  const mix = ownership.mix_by_year;
  assert.equal(total(mix, "public_deal_count") + total(mix, "private_deal_count"), count);
  assert.deepEqual(ownership.deal_size_by_year.map(row => row.year), mix.map(row => row.year));
  for (const row of mix) {
    assert.equal(total(dealTypes.years.filter(item => item.year === row.year)),
      row.public_deal_count + row.private_deal_count, `Inconsistent totals in ${row.year}`);
  }
  return {
    "agreement-index": { sha256, summary, status, dealTypes },
    ownership: { sha256, ownership },
    leaderboards: { sha256, buy_side: rankings(counsel.buy_side), sell_side: rankings(counsel.sell_side) },
  };
}

async function writeFigures() {
  const files = await capture();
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
