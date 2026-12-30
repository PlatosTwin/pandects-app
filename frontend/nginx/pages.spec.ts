import { beforeEach, describe, expect, it, vi } from "vitest";
import pages, { publishedDay, type NginxRequest } from "./pages";

const files = vi.hoisted(() => ({ readFileSync: vi.fn() }));
vi.mock("fs", () => ({ default: files }));

const UUID = "0fda38e0-7c88-50ad-ae06-b69ce29d868e";
const page = {
  agreement_uuid: UUID, target: "Acme, Inc.", acquirer: "Bolt Corp.", filing_date: "2023-09-21", deal_type: "merger",
  url: "https://www.sec.gov/x.htm", counsel: { target: [], acquirer: [] }, opening: [], outline: [], related: [],
  indexable: true, modified_date: "2026-11-01",
};
const list = { years: [{ year: 2023, count: 2 }], year: 2023, results: [page, { ...page, agreement_uuid: "thin", indexable: false }] };

function request(uri: string, status: number, body?: unknown, release: Record<string, string> = { "X-Pandects-Dump-Hash": "r1" }) {
  const sent: { status?: number; body?: string } = {};
  const r = {
    uri,
    variables: { document_root: "/root" },
    headersOut: {} as Record<string, string>,
    subrequest: vi.fn(async () => ({
      status, responseText: body === undefined ? "" : JSON.stringify(body), headersOut: release,
    })),
    error: vi.fn(),
    return: (code: number, text?: string) => void Object.assign(sent, { status: code, body: text }),
  } satisfies NginxRequest;
  return { r, sent };
}

let collected: Record<string, unknown> = {};
function readCollected(file: string) {
  const data = collected[file.replace("/srv/agreement-pages/", "")];
  if (!data) throw new Error("ENOENT");
  return JSON.stringify(data);
}

beforeEach(() => {
  collected = {};
  files.readFileSync.mockImplementation((file: string) =>
    file.startsWith("/srv/") ? readCollected(file) : file.endsWith("/index.html") ? "PLAIN APP"
      : '<title>x</title><!-- SEO:BEGIN --><!-- SEO:END --><div id="served-page"></div>');
});

describe("pages built by nginx", () => {
  it("fills the page of a deal, whatever the case of its id", async () => {
    const { r, sent } = request(`/agreements/${UUID.toUpperCase()}`, 200, page);
    await pages.agreement(r);
    expect(r.subrequest).toHaveBeenCalledWith(`/_pages/agreement-pages/${UUID}`, { args: "" });
    expect(sent.status).toBe(200);
    expect(sent.body).toContain("<title>Acme / Bolt merger agreement (2023) | Pandects</title>");
    expect(sent.body).toContain(`data-path="/agreements/${UUID}"`);
    expect(r.headersOut["X-Robots-Tag"]).toBeUndefined();
    const { "@graph": graph } = JSON.parse(sent.body!.match(/ld\+json">(.*?)<\/script>/)![1]);
    const crumbs = graph.find((node: { "@type": string }) => node["@type"] === "BreadcrumbList").itemListElement;
    expect(crumbs.map((crumb: { item: string }) => crumb.item)).toEqual([
      "https://pandects.org/", "https://pandects.org/agreements/year/2023", `https://pandects.org/agreements/${UUID}`,
    ]);
  });

  it("does not ask the API for what the image holds", async () => {
    collected = { [`${UUID}.json`]: page, "year-2023.json": list, "years.json": list };
    for (const [handler, uri, text] of [
      [pages.agreement, `/agreements/${UUID}`, "Acme / Bolt merger"],
      [pages.year, "/agreements/year/2023", `/agreements/${UUID}`],
      [pages.sitemapIndex, "/sitemap-agreements.xml", "sitemap-agreements-2023.xml"],
      [pages.sitemap, "/sitemap-agreements-2023.xml", `/agreements/${UUID}`],
    ] as const) {
      const { r, sent } = request(uri, 503);
      await handler(r);
      expect(sent.status).toBe(200);
      expect(sent.body).toContain(text);
      expect(r.subrequest).not.toHaveBeenCalled();
    }
  });

  it("asks a crawler to come back while the API's database loads", async () => {
    for (const [status, body] of [[404, undefined], [200, { ...page, indexable: false }]] as const) {
      const { r, sent } = request(`/agreements/${UUID}`, status, body, {});
      await pages.agreement(r);
      expect(sent).toEqual({ status: 503, body: "PLAIN APP" });
      expect(r.headersOut["X-Robots-Tag"]).toBeUndefined();
    }
  });

  it("answers 503, not 500, for data of an unknown shape", async () => {
    collected = { [`${UUID}.json`]: { agreement_uuid: UUID } };
    const { r, sent } = request(`/agreements/${UUID}`, 200, page);
    await pages.agreement(r);
    expect(sent.status).toBe(503);
    expect(r.error).toHaveBeenCalledOnce();
  });

  it.each(["foo-2023", "x.2023", "2023.xml", "20233", "3000", "0999"])("has no year page %s", async (name) => {
    const { r, sent } = request(`/agreements/year/${name}`, 200, list);
    await pages.year(r);
    expect(sent.status).toBe(404);
  });

  it("keeps a thin agreement out of search results", async () => {
    const { r, sent } = request(`/agreements/${UUID}`, 200, { ...page, indexable: false });
    await pages.agreement(r);
    expect(sent.status).toBe(200);
    expect(sent.body).toContain('name="robots" content="noindex,follow"');
    expect(r.headersOut["X-Robots-Tag"]).toBe("noindex, follow");
  });

  it("answers 404 for an unknown deal, and does not ask the API about a wrong id", async () => {
    const unknown = request(`/agreements/${UUID}`, 404);
    await pages.agreement(unknown.r);
    expect(unknown.sent).toEqual({ status: 404, body: "PLAIN APP" });
    expect(unknown.r.headersOut["X-Robots-Tag"]).toBe("noindex, follow");
    const wrong = request("/agreements/nope", 200, page);
    await pages.agreement(wrong.r);
    expect(wrong.sent.status).toBe(404);
    expect(wrong.r.subrequest).not.toHaveBeenCalled();
  });

  it.each([429, 500, 504])("never tells a crawler to drop a page when the API answers %i", async (status) => {
    const { r, sent } = request(`/agreements/${UUID}`, status, {});
    await pages.agreement(r);
    expect(sent).toEqual({ status: 503, body: "PLAIN APP" });
    expect(r.headersOut["X-Robots-Tag"]).toBeUndefined();
    const map = request("/sitemap-agreements.xml", status, {});
    await pages.sitemapIndex(map.r);
    expect(map.sent.status).toBe(503);
  });

  it("lists a year and only its indexable deals in the sitemap", async () => {
    const year = request("/agreements/year/2023", 200, list);
    await pages.year(year.r);
    expect(year.r.subrequest).toHaveBeenCalledWith("/_pages/agreement-pages", { args: "year=2023" });
    expect(year.sent.body).toContain('href="/agreements/thin"');
    const map = request("/sitemap-agreements-2023.xml", 200, list);
    await pages.sitemap(map.r);
    expect([...map.sent.body!.matchAll(/<loc>(.*?)<\/loc>/g)].map((match) => match[1])).toEqual([
      "https://pandects.org/agreements/year/2023", `https://pandects.org/agreements/${UUID}`,
    ]);
    const index = request("/sitemap-agreements.xml", 200, { years: list.years });
    await pages.sitemapIndex(index.r);
    expect(index.sent.body).toContain("<loc>https://pandects.org/sitemap-agreements-2023.xml</loc>");
  });

  it("dates a change by the release that published it", () => {
    expect(publishedDay("2026-11-01")).toBe("2026-11-18");
    expect(publishedDay("2026-11-18")).toBe("2026-11-18");
    expect(publishedDay("2099-01-01")).toBe("2099-01-01");
  });
});
