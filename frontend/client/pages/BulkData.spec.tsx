// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { createElement } from "react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { DumpInfo } from "@shared/insights";

const mocks = vi.hoisted(() => ({
  loading: false,
  error: null as string | null,
  publishedDumps: undefined as DumpInfo[] | undefined,
  refetch: vi.fn(),
  published: null as { count: number; version: string } | null,
  dumps: [] as DumpInfo[],
  trackEvent: vi.fn(),
}));

vi.mock("@/hooks/use-insights", () => ({
  useDumps: () => ({
    dumps: mocks.dumps,
    latestSha256: mocks.dumps.find((dump) => dump.timestamp === "latest")?.sha256 ?? null,
    latestSqlUrl: mocks.dumps.find((dump) => dump.timestamp === "latest")?.sql ?? null,
    isLoading: mocks.loading,
    error: mocks.error,
    apiError: null,
    refetch: mocks.refetch,
  }),
}));
vi.mock("@/lib/published-release", () => ({
  get published() { return mocks.published; },
  get publishedDumps() { return mocks.publishedDumps; },
}));
vi.mock("@/lib/analytics", async (orig) => ({
  ...(await orig<object>()),
  trackEvent: mocks.trackEvent,
}));

import BulkData from "./BulkData";

const SHA = "a".repeat(64);

function renderPage() {
  return render(createElement(MemoryRouter, null, createElement(BulkData)));
}

describe("BulkData", () => {
  beforeEach(() => {
    mocks.loading = false;
    mocks.error = null;
    mocks.publishedDumps = undefined;
    mocks.refetch.mockReset();
    mocks.published = null;
    mocks.trackEvent.mockReset();
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it("keeps the dated CSV available independently of the live dump listing", () => {
    mocks.loading = true;
    mocks.dumps = [];
    renderPage();
    const sample = screen.getByRole("region", { name: "Sample of 60 agreements" });
    expect(sample.id).toBe("sample");
    const link = within(sample).getByRole("link", { name: "Download CSV (21 KB)" });
    expect(link.getAttribute("href")).toBe("/sample/pandects-agreements-2026-12-26.csv");
    expect(link.hasAttribute("download")).toBe(true);
    expect(sample.textContent).toContain("December 26, 2026");
    expect(sample.textContent).toContain("First 10 agreements by UUID");
    const usage = screen.getByRole("region", { name: "Usage" });
    expect(within(usage).getByRole("link", { name: /import guide/ }).getAttribute("href"))
      .toMatch(/\/docs\/guides\/bulk-data-schema#download-verify-and-import$/);
    expect(usage.textContent).toContain("skip triggers");
  });

  it("directs visitors to dated downloads when latest cannot be verified", () => {
    const sql = "https://bulk.example/public_2026-12-26_21-31-56.sql.gz";
    mocks.dumps = [{ timestamp: "public_2026-12-26_21-31-56", sha256: SHA, sql }];
    renderPage();
    expect(screen.getByText(/Choose a dated download below/)).toBeTruthy();
    expect(screen.getAllByRole("link").some(link => link.getAttribute("href") === sql)).toBe(true);
  });

  it("keeps the latest actions visible but disabled while awaiting the dump", () => {
    mocks.loading = true;
    mocks.dumps = [];
    renderPage();
    const latest = within(screen.getByRole("region", { name: "Latest version" }));
    const download = latest.getByRole("link", { name: /Download SQL/ });
    expect(latest.queryByText(/, \d{4}$/)).toBeNull();
    expect(download.hasAttribute("href")).toBe(false);
    expect(download.getAttribute("aria-disabled")).toBe("true");
    for (const button of latest.getAllByRole("button")) {
      expect(button.hasAttribute("disabled")).toBe(true);
    }
    expect(mocks.trackEvent).not.toHaveBeenCalled();
  });

  it("uses the published date only until the live dump supplies its own version", () => {
    mocks.published = { count: 12198, version: "2026-11-18" };
    mocks.loading = true;
    mocks.dumps = [];
    const page = renderPage();
    const latest = within(screen.getByRole("region", { name: "Latest version" }));
    const date = latest.getByText("November 18, 2026");

    mocks.loading = false;
    mocks.dumps = [
      { timestamp: "latest", sha256: SHA },
      { timestamp: "public_2026-12-26_21-31-56", sha256: SHA },
    ];
    page.rerender(createElement(MemoryRouter, null, createElement(BulkData)));
    expect(latest.getByText("December 26, 2026")).toBe(date);
    expect(latest.queryByText("November 18, 2026")).toBeNull();
  });

  it("does not assign a published date to a live dump without a matching checksum", () => {
    mocks.published = { count: 12198, version: "2026-11-18" };
    mocks.dumps = [
      { timestamp: "latest", sha256: SHA },
      { timestamp: "public_2026-11-18_21-31-56", sha256: "b".repeat(64) },
    ];
    renderPage();
    const latest = within(screen.getByRole("region", { name: "Latest version" }));
    expect(latest.queryByText("November 18, 2026")).toBeNull();
  });

  it("pins Download SQL and wget to the displayed checksum even after latest moves", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal("navigator", { clipboard: { writeText } });
    const sql = "https://bulk.example/public_2026-12-26_21-31-56.sql.gz";
    mocks.dumps = [
      { timestamp: "latest", sql: "https://bulk.example/latest.sql.gz", sha256: SHA, size_bytes: 3842424090 },
      { timestamp: "public_2027-01-10_00-00-00", sql: "https://bulk.example/next.sql.gz", sha256: "b".repeat(64) },
      {
        timestamp: "public_2026-12-26_21-31-56",
        sql,
        sha256: SHA,
      },
    ];
    renderPage();

    const latest = within(screen.getByRole("region", { name: "Latest version" }));
    expect(latest.getByText("December 26, 2026")).toBeTruthy();
    expect(latest.getByText("3.84 GB")).toBeTruthy();
    expect(latest.getByText("aaaaaaaa…aaaaaaaa")).toBeTruthy();
    await act(async () => {
      fireEvent.click(latest.getByRole("button", { name: "Copy SHA256" }));
    });
    expect(writeText).toHaveBeenCalledWith(SHA);
    const link = latest.getByRole("link", { name: /Download SQL/ });
    expect(link.getAttribute("href")).toBe(sql);
    expect(link.getAttribute("target")).toBe("_blank");
    link.addEventListener("click", (event) => event.preventDefault());
    fireEvent.click(link);
    expect(mocks.trackEvent).toHaveBeenCalledWith("bulk_download_click", {
      download_type: "sql", dump_version: "latest", is_latest: true,
    });
    await act(async () => {
      fireEvent.click(latest.getByRole("button", { name: "Copy wget command for latest SQL" }));
    });
    expect(writeText).toHaveBeenCalledWith(`wget ${sql}`);
    expect(latest.getByRole("status", { name: "Copy wget" }).textContent).toBe("Copied to clipboard");
    expect(mocks.trackEvent).toHaveBeenCalledWith("bulk_copy_click", {
      copy_target: "wget_latest",
    });
  });

  it("announces a failed copy separately from the button and still tracks the click", async () => {
    const writeText = vi.fn().mockRejectedValue(new Error("Clipboard unavailable"));
    vi.stubGlobal("navigator", { clipboard: { writeText } });
    mocks.dumps = [{ timestamp: "latest", sql: "https://bulk.example/latest.sql.gz" }];
    renderPage();
    const latest = within(screen.getByRole("region", { name: "Latest version" }));
    const button = latest.getByRole("button", { name: "Copy wget command for latest SQL" });
    const status = latest.getByRole("status", { name: "Copy wget" });
    expect(button.contains(status)).toBe(false);
    await act(async () => { fireEvent.click(button); });
    expect(status.textContent).toBe("Copy failed. Try again.");
    expect(button.textContent).toContain(status.textContent);
    expect(mocks.trackEvent).toHaveBeenCalledWith("bulk_copy_click", {
      copy_target: "wget_latest",
    });
  });

  it("renders a dump whose manifest could not be read", () => {
    // When the manifest read fails, the API omits sha256 and size_bytes.
    mocks.dumps = [
      {
        timestamp: "2026-11-18_00-00-00",
        sql: "https://bulk.example/db_dump_2026-11-18.sql.gz",
        warning: "couldn't read manifest",
      },
    ];
    renderPage();

    for (const link of screen.getAllByRole("link", { name: /Manifest/ })) {
      expect(link.hasAttribute("href")).toBe(false);
      expect(link.getAttribute("aria-disabled")).toBe("true");
    }
    for (const button of screen.getAllByRole("button", { name: "Copy SHA256" })) {
      expect(button).toHaveProperty("disabled", true);
    }
  });

  const timestamp = "public_2026-12-26_21-31-56";
  const base = "https://bulk.pandects.org/dumps";
  const sql = `${base}/${timestamp}.sql.gz`;
  const latest = { timestamp: "latest", sql: `${base}/latest.sql.gz`, sha256: SHA, manifest: `${base}/latest.json` };
  const dated = { timestamp, sql, sha256: SHA, manifest: `${sql}.manifest.json` };

  it("keeps verified dated downloads on a listing error without claiming they are current", () => {
    mocks.error = "Failed to fetch";
    mocks.publishedDumps = [{ ...dated, timestamp: "latest" }, dated];
    mocks.dumps = [];
    const page = renderPage();
    expect(screen.getByRole("alert").textContent).toContain("Dated downloads");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(mocks.refetch).toHaveBeenCalledOnce();
    const links = screen.getAllByRole("link", { name: /Download SQL for December 26, 2026/ });
    expect(links.map(link => link.getAttribute("href"))).toEqual([sql, sql]);
    const manifests = screen.getAllByRole("link", { name: /Manifest for December 26/ });
    expect(manifests.map(link => link.getAttribute("href"))).toEqual([dated.manifest, dated.manifest]);
    expect(screen.getByText(/Download and verify on Linux.*December 26, 2026/)).toBeTruthy();
    const cmd = `curl -fLO ${sql} && echo '${SHA}  ${timestamp}.sql.gz' | sha256sum -c -`;
    expect(screen.getByText(cmd, { collapseWhitespace: false })).toBeTruthy();
    expect(screen.queryByText("Same as latest")).toBeNull();
    expect(screen.queryByRole("button", { name: /Copy wget/ })).toBeNull();

    // A failed refresh can leave a previous alias and hash in the query cache.
    mocks.dumps = [latest, dated];
    mocks.loading = true;
    page.rerender(createElement(MemoryRouter, null, createElement(BulkData)));
    expect(screen.getByText(cmd, { collapseWhitespace: false })).toBeTruthy();
    expect(screen.queryByText("Same as latest")).toBeNull();
    expect(screen.queryByRole("button", { name: /Copy wget/ })).toBeNull();

    mocks.error = null;
    mocks.loading = false;
    page.rerender(createElement(MemoryRouter, null, createElement(BulkData)));
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getAllByText("Same as latest")).toHaveLength(2);
  });

  it("does not supply public downloads on a custom API error", () => {
    mocks.error = "Failed to fetch";
    mocks.dumps = [];
    renderPage();
    expect(screen.queryByRole("link", { name: /Download SQL/ })).toBeNull();
    const verify = screen.getByRole("button", { name: /Copy download and verification command for Linux/ });
    expect(verify).toHaveProperty("disabled", true);
  });

  it("links to manifests directly on desktop and mobile and tracks both versions", () => {
    mocks.dumps = [latest, dated];
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    renderPage();
    const links = screen.getAllByRole("link", { name: /Manifest/ });
    expect(screen.getByRole("link", { name: /Manifest for latest release/ })).toBe(links[0]);
    expect(screen.getAllByRole("link", { name: /Manifest for December 26, 2026/ })).toHaveLength(2);
    expect(screen.getAllByRole("link", { name: /Download SQL for December 26, 2026/ })).toHaveLength(2);
    expect(links.map(link => link.getAttribute("href"))).toEqual([dated.manifest, dated.manifest, dated.manifest]);
    for (const link of links) {
      expect(link.getAttribute("target")).toBe("_blank");
      expect(link.getAttribute("rel")).toContain("noopener");
      link.addEventListener("click", (event) => event.preventDefault());
      fireEvent.click(link);
    }
    expect(fetchMock).not.toHaveBeenCalled();
    expect(mocks.trackEvent).toHaveBeenCalledWith("bulk_download_click", {
      download_type: "manifest", dump_version: "latest", is_latest: true,
    });
    expect(mocks.trackEvent).toHaveBeenCalledWith("bulk_dated_download_click", {
      download_type: "manifest", dump_version: timestamp,
    });
  });

  it("keeps the rolling download available when there is no dated match", () => {
    mocks.dumps = [{ ...latest, size_bytes: 3842424090 }, { ...dated, sha256: null, warning: "couldn't read manifest" }];
    renderPage();
    const actions = within(screen.getByRole("region", { name: "Latest version" }));
    expect(actions.getByRole("link", { name: /Download SQL/ }).getAttribute("href")).toBe(latest.sql);
    expect(actions.getByRole("link", { name: /Manifest/ }).getAttribute("href")).toBe(latest.manifest);
    expect(actions.getByText(/always point to the latest release/)).toBeTruthy();
    expect(actions.queryByRole("button", { name: "Copy SHA256" })).toBeNull();
    expect(actions.queryByText("3.84 GB")).toBeNull();
    expect(actions.queryByText("aaaaaaaa…aaaaaaaa")).toBeNull();
  });

  it("does not copy a shell command from a malformed dated URL", () => {
    mocks.dumps = [latest, { ...dated, sql: sql + "; echo unexpected" }];
    renderPage();
    expect(screen.getByRole("button", { name: /Copy wget command/ })).toHaveProperty("disabled", true);
  });

  it.each([["macOS", "shasum -a 256"], ["Linux", "sha256sum"]])(
    "copies a single %s command pinned to the dated file and checksum",
    async (platform, verifier) => {
      const writeText = vi.fn().mockResolvedValue(undefined);
      vi.stubGlobal("navigator", { clipboard: { writeText } });
      mocks.dumps = [latest, dated];
      renderPage();
      const cmd = `curl -fLO ${sql} && echo '${SHA}  ${timestamp}.sql.gz' | ${verifier} -c -`;
      expect(screen.getByText(cmd, { collapseWhitespace: false })).toBeTruthy();
      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: `Copy download and verification command for ${platform}` }));
      });
      expect(writeText).toHaveBeenCalledWith(cmd);
    },
  );

  it.each([
    [latest, { ...dated, sha256: "b".repeat(64) }],
    [latest, { ...dated, sql: sql + "; echo unexpected" }],
    [{ ...latest, sha256: "bad" }, { ...dated, sha256: "bad" }],
  ])("disables combined commands when the release metadata is inconsistent", (alias, version) => {
    mocks.dumps = [alias, version];
    renderPage();
    for (const button of screen.getAllByRole("button", { name: /Copy download and verification/ })) {
      expect(button).toHaveProperty("disabled", true);
    }
  });
});
