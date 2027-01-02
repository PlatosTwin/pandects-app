import { afterEach, describe, expect, it, vi } from "vitest";

const authFetch = vi.fn();
vi.mock("@/lib/auth-fetch", () => ({ authFetch: (url: string, init?: RequestInit) => authFetch(url, init) }));
vi.mock("@/hooks/use-toast", () => ({ toast: vi.fn(() => ({ dismiss: vi.fn() })) }));

const { toast } = await import("@/hooks/use-toast");
const {
  CSV_EXPORT_MAX_PAGES,
  csvEscape,
  downloadBlob,
  downloadCsvFile,
  exportAllPagesForCsv,
  fetchAllPagesForCsv,
  notifyCsvFailed,
  notifyCsvTruncated,
} = await import("./csv-export");

const localDate = await import("./local-date");
const stamp = localDate.localDateStamp;

const source = { tier: "anonymous", getResultId: String } as const;
const publicSections = "https://api.pandects.org/v1/sections";

function page(
  pageNumber: number,
  results: number[],
  totalCount: number,
  hasNext: boolean,
  overrides = {},
) {
  return {
    ok: true,
    json: async () => ({
      results,
      page: pageNumber,
      page_size: 2,
      access: { tier: source.tier },
      total_count: totalCount,
      has_next: hasNext,
      ...overrides,
    }),
  };
}

describe("csvEscape", () => {
  it.each(["=1+1", "+2", "-1+2", "@name", "＝1", "＋2", "－3", "＠name", " \t\r\n\u0000\u200b=1"])(
    "marks a possible spreadsheet formula as text (%j)",
    (value) => {
      expect(csvEscape(value)).toBe(`"'${value}"`);
    },
  );

  it("keeps CSV quoting and embedded quotes intact when marking text", () => {
    expect(csvEscape('= "One, Two"')).toBe(`"'= ""One, Two"""`);
  });

  it("preserves numeric values, ordinary text, multiline XML and empty cells", () => {
    expect(csvEscape(-42.5)).toBe('"-42.5"');
    expect(csvEscape(0)).toBe('"0"');
    expect(csvEscape(" A+B Inc.")).toBe('" A+B Inc."');
    expect(csvEscape('<text id="a">\n=1</text>')).toBe('"<text id=""a"">\n=1</text>"');
    expect([null, undefined, ""].map(csvEscape)).toEqual(["", "", ""]);
  });
});

describe("fetchAllPagesForCsv", () => {
  afterEach(() => {
    authFetch.mockReset();
    vi.useRealTimers();
  });

  it.each(["anonymous", "user"] as const)("stops an unstamped %s public export before combining pages", async (tier) => {
    // Two releases with the same total and no repeated IDs can still lose a row.
    const access = { tier };
    authFetch
      .mockResolvedValueOnce(page(1, [1, 2], 4, true, { access }))
      .mockResolvedValueOnce(page(2, [4, 5], 4, false, { access }));
    const error = await fetchAllPagesForCsv(publicSections, "", { ...source, tier }).catch((e) => e);
    expect(error).toBeInstanceOf(Error);
    expect(authFetch).toHaveBeenCalledTimes(1);
    notifyCsvFailed(error);
    expect(toast).toHaveBeenLastCalledWith(expect.objectContaining({
      description: expect.stringMatching(/release.*try again/i),
    }));
  });

  it("allows a single public page without a release and multiple pages with the same release", async () => {
    const dump = { dump_version: { hash: "a".repeat(64) } };
    authFetch
      .mockResolvedValueOnce(page(1, [1], 1, false))
      .mockResolvedValueOnce(page(1, [1, 2], 3, true, dump))
      .mockResolvedValueOnce(page(2, [3], 3, false, dump));
    expect((await fetchAllPagesForCsv(publicSections, "", source)).rows).toEqual([1]);
    expect((await fetchAllPagesForCsv(publicSections, "", { ...source, dumpHash: dump.dump_version.hash })).rows)
      .toEqual([1, 2, 3]);
  });

  it("allows a custom API without release markers to serve multiple pages", async () => {
    authFetch
      .mockResolvedValueOnce(page(1, [1, 2], 3, true))
      .mockResolvedValueOnce(page(2, [3], 3, false));
    expect((await fetchAllPagesForCsv("https://custom.example/v1/sections", "", source)).rows).toEqual([1, 2, 3]);
  });

  it("aborts a stalled page, explains how to retry and releases the export lock", async () => {
    vi.useFakeTimers();
    authFetch.mockImplementationOnce(() => new Promise(() => {}));
    const failed = exportAllPagesForCsv(publicSections, "", source).catch((error) => error);
    const signal = authFetch.mock.calls[0][1]?.signal;
    expect(signal?.aborted).toBe(false);
    await vi.runOnlyPendingTimersAsync();
    expect(signal.aborted).toBe(true);
    notifyCsvFailed(await failed);
    expect(toast).toHaveBeenLastCalledWith(expect.objectContaining({
      description: expect.stringMatching(/timed out.*try again/i),
    }));
    authFetch.mockResolvedValueOnce(page(1, [7], 1, false));
    expect((await exportAllPagesForCsv(publicSections, "", source))?.rows).toEqual([7]);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("pages through the submitted query until the last page", async () => {
    authFetch
      .mockResolvedValueOnce(page(1, [1, 2], 3, true))
      .mockResolvedValueOnce(page(2, [3], 3, false));

    const out = await fetchAllPagesForCsv<number>("v1/sections", "year=2024&page=7&page_size=25", source);

    expect(out).toEqual({
      rows: [1, 2, 3],
      totalCount: 3,
      totalCountIsApproximate: false,
      truncated: false,
    });
    const urls = authFetch.mock.calls.map(([url]) => new URL(url, "http://x"));
    expect(urls.map((u) => u.searchParams.get("page"))).toEqual(["1", "2"]);
    expect(urls.every((u) => u.searchParams.get("page_size") === "100")).toBe(true);
    expect(urls.every((u) => u.searchParams.get("year") === "2024")).toBe(true);
  });

  it.each([
    ["a repeated row", page(2, [2], 3, false)],
    ["a missing page", page(3, [3], 3, false)],
    ["a changed offset", page(2, [3], 3, false, { page_size: 10 })],
    ["a changed release", page(2, [3], 3, false, { dump_version: { hash: "next" } })],
    ["a changed exact count", page(2, [3, 4], 4, false)],
    ["an empty page", page(2, [], 2, false)],
    ["an incomplete final page", page(2, [3], 4, false)],
  ])("rejects %s before saving a CSV", async (_, nextPage) => {
    authFetch
      .mockResolvedValueOnce(page(1, [1, 2], 3, true))
      .mockResolvedValueOnce(nextPage);
    const error = await fetchAllPagesForCsv<number>("v1/sections", "", source).catch((e) => e);
    expect(error).toBeInstanceOf(Error);
    notifyCsvFailed(error);
    expect(toast).toHaveBeenLastCalledWith(expect.objectContaining({
      title: "CSV export failed",
      description: expect.stringContaining("Run the search again"),
    }));
  });

  it("accepts the final page when the estimate differs from the result count", async () => {
    authFetch.mockResolvedValueOnce(page(1, [1], 17, false, { total_count_is_approximate: true }));
    const out = await fetchAllPagesForCsv<number>("v1/sections", "", source);
    expect(out.rows).toEqual([1]);
    expect(out.truncated).toBe(false);
  });

  it.each([
    ["anonymous", 10, 200],
    ["user", 100, 2000],
  ] as const)("caps a partial %s export at 20 pages", async (tier, size, count) => {
    authFetch.mockImplementation(async (url: string) => {
      const n = Number(new URL(url).searchParams.get("page"));
      const rows = Array.from({ length: size }, (_, i) => (n - 1) * size + i);
      return page(n, rows, 3000, true, { page_size: size, access: { tier } });
    });
    const out = await fetchAllPagesForCsv<number>("v1/sections", "", { ...source, tier });

    expect(authFetch).toHaveBeenCalledTimes(CSV_EXPORT_MAX_PAGES);
    expect(out.rows).toEqual(Array.from({ length: count }, (_, i) => i));
    expect(out.truncated).toBe(true);
    expect(out.totalCount).toBe(3000);
  });

  it("never reports a page floor as the size of a partial export", async () => {
    authFetch.mockImplementation(async (url: string) => {
      const n = Number(new URL(url).searchParams.get("page"));
      return page(n, [n], n + 1, true, {
        page_size: 1,
        total_count_is_approximate: true,
        count_metadata: { method: "filtered_lower_bound" },
      });
    });
    const out = await fetchAllPagesForCsv<number>("v1/sections", "", source);
    expect(out.totalCount).toBeNull();
    expect(out.truncated).toBe(true);
    notifyCsvTruncated(out.rows.length, out.totalCount, out.totalCountIsApproximate, false);
    expect(toast).toHaveBeenLastCalledWith({
      title: "Partial CSV export",
      description: "The file holds the first 20 results. Narrow the filters to export the rest.",
    });
  });

  it("throws instead of silently exporting the current page", async () => {
    authFetch.mockResolvedValueOnce({ ok: false, status: 429, statusText: "Too Many" });

    await expect(fetchAllPagesForCsv("v1/sections", "", source)).rejects.toThrow("HTTP 429");
  });

  it("keeps progress visible and explains why a second export did not start", async () => {
    let release: (value: unknown) => void = () => {};
    authFetch.mockImplementationOnce(
      () => new Promise((resolve) => (release = resolve)),
    );

    const first = exportAllPagesForCsv<number>("v1/sections", "year=2024", source);
    const second = await exportAllPagesForCsv<number>("v1/sections", "year=2025", source);
    release(page(1, [1], 1, false));

    expect(second).toBeNull();
    expect((await first)?.rows).toEqual([1]);
    const calls = vi.mocked(toast).mock;
    expect(calls.calls.at(-2)?.[0]).toMatchObject({ duration: Infinity });
    expect(calls.calls.at(-1)?.[0]).toMatchObject({
      title: "A CSV export is already running",
      duration: Infinity,
    });
    expect(calls.results.at(-1)?.value.dismiss).toHaveBeenCalledOnce();
    expect(authFetch).toHaveBeenCalledTimes(1);
  });
});

describe("downloadBlob", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it("clicks a temporary link with the file name, then revokes the URL", () => {
    vi.useFakeTimers();
    const link = { href: "", download: "", click: vi.fn(), remove: vi.fn() };
    const appendChild = vi.fn();
    vi.stubGlobal("document", { createElement: vi.fn(() => link), body: { appendChild } });
    vi.stubGlobal("window", { setTimeout });
    const createObjectURL = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:1");
    const revokeObjectURL = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    const blob = new Blob(["text"]);

    downloadBlob(blob, "tree.txt");

    expect(createObjectURL).toHaveBeenCalledWith(blob);
    expect(link).toMatchObject({ href: "blob:1", download: "tree.txt" });
    expect(appendChild).toHaveBeenCalledWith(link);
    expect(link.click).toHaveBeenCalledTimes(1);
    expect(link.remove).toHaveBeenCalledTimes(1);
    expect(revokeObjectURL).not.toHaveBeenCalled();
    vi.runAllTimers();
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:1");
  });
});

describe("downloadCsvFile", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it("marks the file as UTF-8 and names it with the viewer's own date", async () => {
    // Late evening in New York is already the next day in UTC.
    vi.useFakeTimers({ now: new Date("2026-12-29T03:30:00Z") });
    vi.spyOn(localDate, "localDateStamp").mockImplementation(() => stamp(new Date(), "America/New_York"));
    const link = { href: "", download: "", click: vi.fn(), remove: vi.fn() };
    vi.stubGlobal("document", { createElement: () => link, body: { appendChild: vi.fn() } });
    vi.stubGlobal("window", { setTimeout });
    const createObjectURL = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:1");

    downloadCsvFile("ma_deals", ["Target", "Text"], ['"Acme","“Fee”"']);

    const bytes = new Uint8Array(await (createObjectURL.mock.calls[0][0] as Blob).arrayBuffer());
    expect([...bytes.slice(0, 3)]).toEqual([0xef, 0xbb, 0xbf]);
    // The decoder drops the mark, as a spreadsheet does.
    expect(new TextDecoder().decode(bytes)).toBe('Target,Text\n"Acme","“Fee”"');
    expect(link.download).toBe("ma_deals_2026-12-28.csv");
  });
});

describe("notifyCsvTruncated", () => {
  it("prints counts in en-US whatever the viewer's default locale", () => {
    const realToLocaleString = Number.prototype.toLocaleString;
    const spy = vi.spyOn(Number.prototype, "toLocaleString").mockImplementation(function (
      this: number,
      locales?: Intl.LocalesArgument,
      options?: Intl.NumberFormatOptions,
    ) {
      return realToLocaleString.call(this, locales ?? "de-DE", options);
    });
    notifyCsvTruncated(1234, 56789, true, true);
    spy.mockRestore();
    expect(vi.mocked(toast)).toHaveBeenLastCalledWith({
      title: "Partial CSV export",
      description:
        "The file holds the first 1,234 of about 56,789 results. Sign in to export up to 2,000 rows.",
    });
  });
});
