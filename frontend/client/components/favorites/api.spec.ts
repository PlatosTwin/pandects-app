import { afterEach, describe, expect, it, vi } from "vitest";

const apiPost = vi.fn();
const apiRequest = vi.fn();
vi.mock("@/lib/api/client", () => ({
  apiPost: (path: string, json: unknown) => apiPost(path, json),
  apiRequest: (path: string, init: unknown) => apiRequest(path, init),
}));

const { fetchAgreementMetadataBatch, fetchSectionDetailsBatch, setFavoriteProjects } = await import("./api");

afterEach(() => apiPost.mockReset());

it("replaces the projects of a favorite in one request", async () => {
  await setFavoriteProjects("f", ["q", "r"]);
  expect(apiRequest).toHaveBeenCalledExactlyOnceWith("v1/me/favorites/f/projects", {
    method: "PUT", json: { project_ids: ["q", "r"] },
  });
});

describe("favorites batch fetchers", () => {
  it("sends unique uuids in chunks of 500 and maps misses to null", async () => {
    const uuids = Array.from({ length: 501 }, (_, i) => `a${i}`);
    apiPost.mockImplementation(async (_path: string, json: { agreement_uuids: string[] }) => ({
      agreements: Object.fromEntries(
        json.agreement_uuids.filter((u) => u !== "a3").map((u) => [u, { uuid: u }]),
      ),
    }));

    const result = await fetchAgreementMetadataBatch([...uuids, "a0", ""]);

    expect(apiPost).toHaveBeenCalledTimes(2);
    expect(apiPost.mock.calls[0][0]).toBe("v1/me/favorites/agreement-metadata");
    expect(apiPost.mock.calls[0][1].agreement_uuids).toHaveLength(500);
    expect(apiPost.mock.calls[1][1].agreement_uuids).toEqual(["a500"]);
    expect(Object.keys(result)).toHaveLength(501);
    expect(result.a0).toEqual({ uuid: "a0" });
    expect(result.a3).toBeNull();
  });

  it("leaves out the agreements of a failed chunk, because null means no longer available", async () => {
    apiPost.mockRejectedValueOnce(new Error("boom")).mockResolvedValueOnce({ agreements: {} });
    const uuids = Array.from({ length: 501 }, (_, i) => `a${i}`);
    expect(await fetchAgreementMetadataBatch(uuids)).toEqual({ a500: null });
  });

  it("leaves out a failed section chunk and resolves a missing map to nulls", async () => {
    apiPost.mockRejectedValueOnce(new Error("boom"));
    expect(await fetchSectionDetailsBatch(["s1"])).toEqual({});

    apiPost.mockResolvedValueOnce({});
    expect(await fetchSectionDetailsBatch(["s2"])).toEqual({ s2: null });
    expect(apiPost).toHaveBeenLastCalledWith("v1/me/favorites/section-details", {
      section_uuids: ["s2"],
    });
  });

  it("makes no request for an empty list", async () => {
    expect(await fetchAgreementMetadataBatch([])).toEqual({});
    expect(apiPost).not.toHaveBeenCalled();
  });
});
