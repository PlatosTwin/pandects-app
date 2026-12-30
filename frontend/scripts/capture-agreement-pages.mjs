// Collects what the pages of all agreements show, once for each data release.
// The deploy puts the files into the web server image, so that a crawler can
// read every page without a request to the API or its database.
//
//   node scripts/capture-agreement-pages.mjs <folder> [minutes]
//
// It asks for one page at a time, because the live site shares the database.
// A stopped run goes on where it ended. The file "complete" marks a full set.
import assert from "node:assert/strict";
import { existsSync, readFileSync, realpathSync } from "node:fs";
import { mkdir, readdir, rename, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { pathToFileURL } from "node:url";
import dumps from "./published-dumps.json" with { type: "json" };

const API = "https://api.pandects.org/v1/agreement-pages";
const TRIES = 6;

/** The pages show headings, not their ids, which are most of the answer. */
export function slim(page) {
  return {
    ...page,
    outline: page.outline.map(({ title, sections }) => ({
      title,
      sections: sections.map((section) => ({ title: section.title })),
    })),
  };
}

export async function capture(folder, {
  release = dumps[0].sha256, minutes = 330, request = fetch, wait = sleep, now = Date.now,
} = {}) {
  const end = now() + minutes * 60_000;
  const file = (name) => path.join(folder, `${name}.json`);
  await mkdir(folder, { recursive: true });
  const releaseFile = path.join(folder, "release");
  if (!existsSync(releaseFile) || readFileSync(releaseFile, "utf8") !== release) {
    // Another release's files.
    for (const name of await readdir(folder)) {
      if (/^(?:[\w-]+\.json(?:\.part)?|release|complete)$/.test(name)) await rm(path.join(folder, name));
    }
    await writeFile(releaseFile, release);
  }
  if (existsSync(path.join(folder, "complete"))) return { complete: true, fetched: 0 };

  async function read(query) {
    for (let attempt = 1; ; attempt += 1) {
      let problem;
      try {
        const response = await request(API + query, { signal: AbortSignal.timeout(60_000), redirect: "error" });
        if (response.ok) {
          const hash = response.headers.get("X-Pandects-Dump-Hash");
          // The API leaves the hash out while it cannot check its release.
          if (hash) assert.equal(hash, release, "The API serves another release");
          if (hash) return await response.json();
          problem = "no release hash";
        } else if (response.status === 404) {
          return null;
        } else {
          problem = `HTTP ${response.status}`;
        }
      } catch (error) {
        if (error instanceof assert.AssertionError) throw error;
        problem = error;
      }
      if (attempt === TRIES) throw new Error(`No answer for ${query || "the years"}`, { cause: problem });
      await wait(attempt * 15_000);
    }
  }
  async function save(name, data) {
    // A run that stops in the middle of a file must not leave half of it.
    await writeFile(`${file(name)}.part`, JSON.stringify(data));
    await rename(`${file(name)}.part`, file(name));
  }

  const { years } = await read("");
  assert(years.length > 0, "No filing years");
  await save("years", { years });
  const agreements = [];
  for (const { year, count } of years) {
    const list = await read(`?year=${year}`);
    assert.equal(list?.results.length, count, `Wrong number of agreements for ${year}`);
    await save(`year-${year}`, list);
    agreements.push(...list.results.map((agreement) => agreement.agreement_uuid));
  }
  const missing = agreements.filter((uuid) => !existsSync(file(uuid)));
  let fetched = 0;
  for (const uuid of missing) {
    if (now() > end) {
      console.log(`Stopped after ${minutes} minutes with ${missing.length - fetched} pages left`);
      return { complete: false, fetched };
    }
    const page = await read(`/${uuid}`);
    assert(page, `${uuid} is in the list but has no page`);
    await save(uuid, slim(page));
    fetched += 1;
    if (fetched % 250 === 0) console.log(`PROGRESS ${agreements.length - missing.length + fetched}/${agreements.length}`);
  }
  await writeFile(path.join(folder, "complete"), "");
  console.log(`Collected ${agreements.length} agreement pages`);
  return { complete: true, fetched };
}

if (process.argv[1] && import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href) {
  const [folder, minutes] = process.argv.slice(2);
  assert(folder, "Name the folder for the pages");
  await capture(folder, minutes ? { minutes: Number(minutes) } : {});
}
