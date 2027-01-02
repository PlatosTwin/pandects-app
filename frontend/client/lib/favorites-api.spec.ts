import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// Runs below authFetch, at the real `fetch` boundary, so the requests stay
// pinned when the module's internals change.

type FavoritesApi = typeof import("./favorites-api");

interface SentRequest {
  url: string;
  method: string;
  headers: Record<string, string>;
  body: string | undefined;
}

const CSRF = "csrf-cookie-token";
// gunicorn's default limit for a request line.
const REQUEST_LINE_LIMIT = 4094;

let sent: SentRequest[] = [];
let respond: (url: string) => unknown = () => ({});

async function loadApi() {
  vi.resetModules();
  vi.stubEnv("VITE_AUTH_SESSION_TRANSPORT", "cookie");
  vi.stubGlobal("window", globalThis);
  vi.stubGlobal("document", { cookie: `pdcts_csrf=${CSRF}` });
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
      const headers: Record<string, string> = {};
      new Headers(init.headers).forEach((value, key) => {
        headers[key] = value;
      });
      expect(init.credentials).toBe("include");
      sent.push({
        url: String(input),
        method: (init.method ?? "GET").toUpperCase(),
        headers,
        body: init.body == null ? undefined : String(init.body),
      });
      return new Response(JSON.stringify(respond(String(input))), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }),
  );
  const api = await import("./favorites-api");
  const { API_BASE_URL } = await import("./api-config");
  return { api, base: API_BASE_URL };
}

beforeEach(() => {
  sent = [];
  respond = () => ({});
});
afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

interface Case {
  name: string;
  call: (api: FavoritesApi) => Promise<unknown>;
  url: string;
  method: "GET" | "POST" | "PATCH" | "DELETE";
  body?: unknown;
}

const CASES: Case[] = [
  { name: "listFavorites", call: (a) => a.listFavorites(), url: "v1/me/favorites", method: "GET" },
  {
    name: "listFavorites filtered by excerpts",
    call: (a) => a.listFavorites("excerpt"),
    url: "v1/me/favorites?item_type=excerpt",
    method: "GET",
  },
  {
    name: "listFavorites filtered by excerpt source agreement",
    call: (a) => a.listFavorites("excerpt", "A"),
    url: "v1/me/favorites?item_type=excerpt&excerpt_agreement_uuid=A",
    method: "GET",
  },
  {
    name: "listFavoriteProjects",
    call: (a) => a.listFavoriteProjects(),
    url: "v1/me/favorite-projects",
    method: "GET",
  },
  {
    name: "createProject",
    call: (a) => a.createProject({ name: "Deals", color: "red" }),
    url: "v1/me/favorite-projects",
    method: "POST",
    body: { name: "Deals", color: "red" },
  },
  {
    name: "patchProject",
    call: (a) => a.patchProject("p1", { name: "New" }),
    url: "v1/me/favorite-projects/p1",
    method: "PATCH",
    body: { name: "New" },
  },
  {
    name: "deleteProject",
    call: (a) => a.deleteProject("p1"),
    url: "v1/me/favorite-projects/p1",
    method: "DELETE",
  },
  {
    name: "deleteProject with reassign",
    call: (a) => a.deleteProject("p1", "p 2"),
    url: "v1/me/favorite-projects/p1?reassign_project_id=p+2",
    method: "DELETE",
  },
  {
    name: "deleteProject with a blank reassign",
    call: (a) => a.deleteProject("p1", ""),
    url: "v1/me/favorite-projects/p1",
    method: "DELETE",
  },
  {
    name: "bulkMoveFavorites",
    call: (a) => a.bulkMoveFavorites(["f1", "f2"], "p1"),
    url: "v1/me/favorites/bulk-move",
    method: "POST",
    body: { favorite_ids: ["f1", "f2"], project_id: "p1" },
  },
  {
    name: "bulkCopyFavorites",
    call: (a) => a.bulkCopyFavorites(["f1"], ["p1", "p2"]),
    url: "v1/me/favorites/bulk-copy",
    method: "POST",
    body: { favorite_ids: ["f1"], project_ids: ["p1", "p2"] },
  },
  {
    name: "bulkUpdateFavoriteTags",
    call: (a) => a.bulkUpdateFavoriteTags(["f1"], ["t1"], "add"),
    url: "v1/me/favorites/bulk-tags",
    method: "POST",
    body: { favorite_ids: ["f1"], tag_ids: ["t1"], action: "add" },
  },
  {
    name: "favoritesExists",
    call: (a) => a.favoritesExists("section", ["s1", "s2"]),
    url: "v1/me/favorites/exists?item_type=section&item_uuids=s1%2Cs2",
    method: "GET",
  },
  {
    name: "upsertFavorite",
    call: (a) =>
      a.upsertFavorite({ item_type: "section", item_uuid: "s1", project_id: "p1" }),
    url: "v1/me/favorites?view=minimal",
    method: "POST",
    body: { item_type: "section", item_uuid: "s1", project_id: "p1" },
  },
  {
    name: "patchFavorite",
    call: (a) => a.patchFavorite("f1", { note: "n" }),
    url: "v1/me/favorites/f1",
    method: "PATCH",
    body: { note: "n" },
  },
  {
    name: "deleteFavorite",
    call: (a) => a.deleteFavorite("f1"),
    url: "v1/me/favorites/f1",
    method: "DELETE",
  },
  { name: "listTags", call: (a) => a.listTags(), url: "v1/me/tags", method: "GET" },
  {
    name: "createTag",
    call: (a) => a.createTag({ name: "hot", color: "red" }),
    url: "v1/me/tags",
    method: "POST",
    body: { name: "hot", color: "red" },
  },
  {
    name: "patchTag",
    call: (a) => a.patchTag("t1", { name: "cold" }),
    url: "v1/me/tags/t1",
    method: "PATCH",
    body: { name: "cold" },
  },
  {
    name: "deleteTag",
    call: (a) => a.deleteTag("t1"),
    url: "v1/me/tags/t1",
    method: "DELETE",
  },
  {
    name: "getFavoriteTags",
    call: (a) => a.getFavoriteTags("f1"),
    url: "v1/me/favorites/f1/tags",
    method: "GET",
  },
];

describe("favorites-api request bytes", () => {
  it.each(CASES)("$name", async (c) => {
    respond = () => ({
      favorites: {},
      projects: [],
      project: {},
      project_ids: [],
      tags: [],
      tag: {},
      favorite: { project_id: "p1" },
    });
    const { api, base } = await loadApi();
    await c.call(api);

    expect(sent).toHaveLength(1);
    const headers: Record<string, string> = {};
    if (c.body !== undefined) headers["content-type"] = "application/json";
    if (c.method !== "GET") headers["x-csrf-token"] = CSRF;
    expect(sent[0]).toEqual({
      url: `${base}/${c.url}`,
      method: c.method,
      headers,
      body: c.body === undefined ? undefined : JSON.stringify(c.body),
    });
  });

  it("covers every exported request function", async () => {
    const { api } = await loadApi();
    const exported = Object.entries(api)
      .filter(([, value]) => typeof value === "function")
      .map(([name]) => name)
      .sort();
    const covered = [...new Set(CASES.map((c) => c.name.split(" ")[0]))].sort();
    expect(covered).toEqual(exported);
  });
});

describe("favoritesExists", () => {
  it("makes no request for an empty list", async () => {
    const { api } = await loadApi();
    expect(await api.favoritesExists("section", [])).toEqual({});
    expect(sent).toHaveLength(0);
  });

  it("sends a long agreement's sections in batches and merges the answers", async () => {
    const { api } = await loadApi();
    const uuids = Array.from(
      { length: api.FAVORITES_EXISTS_BATCH_SIZE * 2 + 5 },
      (_, i) => `17dbbed7-d85b-5266-b967-${String(i).padStart(12, "0")}`,
    );
    respond = (url) => {
      const batch = new URL(url).searchParams.get("item_uuids")!.split(",");
      return { favorites: { [batch[0]]: `fav-${batch[0].slice(-3)}` } };
    };

    const found = await api.favoritesExists("section", uuids);

    expect(sent).toHaveLength(3);
    for (const { url } of sent) {
      const parsed = new URL(url);
      expect(parsed.pathname.length + parsed.search.length).toBeLessThan(
        REQUEST_LINE_LIMIT - 100,
      );
    }
    const all = sent.flatMap(({ url }) =>
      new URL(url).searchParams.get("item_uuids")!.split(","),
    );
    expect(all).toEqual(uuids);
    expect(Object.keys(found)).toEqual([
      uuids[0],
      uuids[api.FAVORITES_EXISTS_BATCH_SIZE],
      uuids[api.FAVORITES_EXISTS_BATCH_SIZE * 2],
    ]);
  });
});

describe("bulkUpdateFavoriteTags", () => {
  it("sends more tags than one request takes in parts and returns the last answer", async () => {
    const { api } = await loadApi();
    respond = () => ({ updated: sent.length });
    const tags = Array.from({ length: 41 }, (_, i) => `t${i}`);

    const answer = await api.bulkUpdateFavoriteTags(["f1"], tags, "add");

    const parts = sent.map(({ body }) => (JSON.parse(body!) as { tag_ids: string[] }).tag_ids);
    expect(parts.map((part) => part.length)).toEqual([20, 20, 1]);
    expect(parts.flat()).toEqual(tags);
    expect(answer).toEqual({ updated: 3 });
  });

  it("hands over what was saved before a later part failed", async () => {
    const { api } = await loadApi();
    respond = () => {
      if (sent.length === 2) throw new TypeError("Failed to fetch");
      return { updated: sent.length };
    };
    const tags = Array.from({ length: 41 }, (_, i) => `t${i}`);
    const saved = vi.fn();

    await expect(api.bulkUpdateFavoriteTags(["f1"], tags, "add", saved)).rejects.toMatchObject({ code: "network" });

    expect(sent).toHaveLength(2);
    expect(saved.mock.calls).toEqual([[{ updated: 1 }]]);
  });
});
