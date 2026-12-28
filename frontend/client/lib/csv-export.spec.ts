import { afterEach, describe, expect, it, vi } from "vitest";

const authFetch = vi.fn();
vi.mock("@/lib/auth-fetch", () => ({ authFetch: (url: string) => authFetch(url) }));
vi.mock("@/hooks/use-toast", () => ({ toast: vi.fn(() => ({ dismiss: vi.fn() })) }));

const { toast } = await import("@/hooks/use-toast");
const {
  CSV_EXPORT_MAX_PAGES,
  downloadBlob,
  exportAllPagesForCsv,
  fetchAllPagesForCsv,
  notifyCsvTruncated,
} = await import("./csv-export");

function page(results: number[], totalCount: number, hasNext: boolean) {
  return {
    ok: true,
    json: async () => ({ results, total_count: totalCount, has_next: hasNext }),
  };
}

describe("fetchAllPagesForCsv", () => {
  afterEach(() => authFetch.mockReset());

  it("pages through the submitted query until the last page", async () => {
    authFetch
      .mockResolvedValueOnce(page([1, 2], 3, true))
      .mockResolvedValueOnce(page([3], 3, false));

    const out = await fetchAllPagesForCsv<number>("v1/sections", "year=2024&page=7&page_size=25");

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

  it("stops at the page cap and reports a partial export", async () => {
    authFetch.mockImplementation(async () => page([1], 999, true));

    const out = await fetchAllPagesForCsv<number>("v1/sections", "");

    expect(authFetch).toHaveBeenCalledTimes(CSV_EXPORT_MAX_PAGES);
    expect(out.truncated).toBe(true);
    expect(out.totalCount).toBe(999);
  });

  it("never reports a page floor as the size of a partial export", async () => {
    authFetch.mockImplementation(async () => ({
      ok: true,
      json: async () => ({
        results: [1], total_count: 2, has_next: true, total_count_is_approximate: true,
        count_metadata: { method: "filtered_lower_bound" },
      }),
    }));
    const out = await fetchAllPagesForCsv<number>("v1/sections", "");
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

    await expect(fetchAllPagesForCsv("v1/sections", "")).rejects.toThrow("HTTP 429");
  });

  it("ignores a second export while one is running", async () => {
    let release: (value: unknown) => void = () => {};
    authFetch.mockImplementationOnce(
      () => new Promise((resolve) => (release = resolve)),
    );

    const first = exportAllPagesForCsv<number>("v1/sections", "");
    const second = await exportAllPagesForCsv<number>("v1/sections", "");
    release(page([1], 1, false));

    expect(second).toBeNull();
    expect((await first)?.rows).toEqual([1]);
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
