// @vitest-environment jsdom
import { cleanup, render, screen, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

import { BulkReleases } from "./BulkReleases";

const release = (version: string) => ({ version, dump_key: `dumps/${version}`, dump_sha256: version });
const snapshot = { releases: ["2026-12-26", "2026-11-26", "2026-10-26"].map(release) };
const build = vi.hoisted(() => ({ published: null as unknown }));
vi.mock("@/lib/published-release", () => ({
  get published() {
    return build.published;
  },
}));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

/** Renders the table with this changelog answer, and returns the address asked for and the rows shown. */
async function show(published: unknown, answer: string[]) {
  build.published = published;
  const fetch = vi.fn(async (_url: string) => Response.json({ releases: answer.map(release) }));
  vi.stubGlobal("fetch", fetch);
  const client = new QueryClient();
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <BulkReleases dumps={[]} />
      </MemoryRouter>
    </QueryClientProvider>,
  );
  await vi.waitFor(() => expect(client.isFetching()).toBe(0));
  expect(fetch).toHaveBeenCalledOnce();
  const rows = within(screen.getByRole("table", { name: "Bulk releases" })).getAllByRole("row").slice(1);
  return {
    url: String(fetch.mock.calls[0][0]),
    versions: rows.map((row) => within(row).getByRole("rowheader").textContent),
  };
}

describe("homepage releases", () => {
  it("asks only for releases newer than the built-in ones", async () => {
    const { url, versions } = await show(snapshot, []);
    expect(url).toMatch(/\/v1\/changelog\?since=2026-12-26$/);
    expect(versions).toEqual(["Dec 26, 2026", "Nov 26, 2026", "Oct 26, 2026"]);
  });

  it("puts a newer release first and keeps three rows", async () => {
    const { versions } = await show(snapshot, ["2027-01-26"]);
    expect(versions).toEqual(["Jan 26, 2027", "Dec 26, 2026", "Nov 26, 2026"]);
  });

  it("asks for the whole list without built-in releases", async () => {
    const { url, versions } = await show(null, ["2027-01-26", "2026-12-26", "2026-11-26", "2026-10-26"]);
    expect(url).toMatch(/\/v1\/changelog$/);
    expect(versions).toEqual(["Jan 26, 2027", "Dec 26, 2026", "Nov 26, 2026"]);
  });
});
