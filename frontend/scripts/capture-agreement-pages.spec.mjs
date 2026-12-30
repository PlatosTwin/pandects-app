import { mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { capture } from "./capture-agreement-pages.mjs";

let folder;
beforeEach(() => {
  folder = mkdtempSync(path.join(os.tmpdir(), "agreement-pages-"));
  vi.spyOn(console, "log").mockImplementation(() => {});
});
afterEach(() => rmSync(folder, { recursive: true }));

const page = (uuid) => ({ agreement_uuid: uuid, outline: [{ title: "I", sections: [{ section_uuid: "s", title: "1.1" }] }] });
function api({ hash = "r1", failures = 0, uuids = ["a", "b"] } = {}) {
  let left = failures;
  return vi.fn(async (url) => {
    const query = url.split("agreement-pages")[1];
    if (query && left-- > 0) return new Response("", { status: 503 });
    const body = query === "" ? { years: [{ year: 2023, count: uuids.length }] }
      : query === "?year=2023" ? { results: uuids.map((agreement_uuid) => ({ agreement_uuid })) }
        : page(query.slice(1));
    return Response.json(body, { headers: hash ? { "X-Pandects-Dump-Hash": hash } : {} });
  });
}
const options = { release: "r1", wait: async () => {} };
const read = (name) => JSON.parse(readFileSync(path.join(folder, name), "utf8"));

it("saves the years, their lists, and every page without section ids", async () => {
  await expect(capture(folder, { ...options, request: api({ failures: 3 }) })).resolves.toEqual({ complete: true, fetched: 2 });
  expect(readdirSync(folder).sort()).toEqual(["a.json", "b.json", "complete", "release", "year-2023.json", "years.json"]);
  expect(read("a.json").outline).toEqual([{ title: "I", sections: [{ title: "1.1" }] }]);

  const again = api();
  await capture(folder, { ...options, request: again });
  expect(again).not.toHaveBeenCalled();
});

it("goes on after a stopped run, and starts over for a new release", async () => {
  let clock = 0;
  const stopped = await capture(folder, { ...options, request: api(), minutes: 1, now: () => (clock += 40_000) });
  expect(stopped).toEqual({ complete: false, fetched: 1 });
  expect(readdirSync(folder)).not.toContain("complete");
  await expect(capture(folder, { ...options, request: api() })).resolves.toEqual({ complete: true, fetched: 1 });

  await capture(folder, { ...options, release: "r2", request: api({ hash: "r2", uuids: ["c"] }) });
  expect(readdirSync(folder).sort()).toEqual(["c.json", "complete", "release", "year-2023.json", "years.json"]);
});

it("never mixes releases, and gives up on an API that does not answer", async () => {
  await expect(capture(folder, { ...options, request: api({ hash: "r0" }) })).rejects.toThrow("another release");
  await expect(capture(folder, { ...options, request: api({ hash: null }) })).rejects.toThrow("No answer");
  await expect(capture(folder, { ...options, request: api({ failures: 99 }) })).rejects.toThrow("No answer");
  expect(readdirSync(folder)).not.toContain("complete");
});
