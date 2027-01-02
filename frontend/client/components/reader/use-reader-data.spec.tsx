// @vitest-environment jsdom
import { createElement, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/auth-fetch", () => ({ authFetch: vi.fn() }));

import { authFetch } from "@/lib/auth-fetch";
import { API_BASE_URL } from "@/lib/api-config";
import { ApiError } from "@/lib/api/client";
import { parseAgreementOrigin } from "@/lib/agreement-links";
import { useReaderMatches } from "./use-reader-data";

const mockAuthFetch = vi.mocked(authFetch);
const ORIGIN = parseAgreementOrigin("/search?standard_id=x");

function wrapper({ children }: { children: ReactNode }) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return createElement(QueryClientProvider, { client }, children);
}

afterEach(() => {
  mockAuthFetch.mockReset();
});

describe("useReaderMatches", () => {
  it("re-runs the search for this agreement and dedupes the matches", async () => {
    mockAuthFetch.mockResolvedValue(
      new Response(
        JSON.stringify({
          results: [{ section_uuid: "s1" }, { section_uuid: "s1" }, { section_uuid: "s2" }],
          total_count: 3,
          has_next: false,
          access: { tier: "user" },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const { result } = renderHook(() => useReaderMatches(ORIGIN, "agr-1"), { wrapper });
    await waitFor(() => expect(result.current.isSuccess).toBe(true));

    expect(result.current.data).toEqual({ sectionUuids: ["s1", "s2"], hasMore: false });
    expect(result.current.hasNextPage).toBe(false);
    const [url, init] = mockAuthFetch.mock.calls[0]!;
    expect(String(url)).toBe(
      `${API_BASE_URL}/v1/sections?standard_id=x&agreement_uuid=agr-1&page_size=100&include_dump=false`,
    );
    expect(init?.method).toBe("GET");
    expect(init?.signal).toBeInstanceOf(AbortSignal);
  });

  it("loads more clauses on request and dedupes sections across pages", async () => {
    const page = (uuids: string[], hasNext: boolean) =>
      Response.json({
        results: uuids.map((section_uuid) => ({ section_uuid })),
        has_next: hasNext,
        total_count: 4,
        access: { tier: "user" },
      });
    mockAuthFetch
      .mockResolvedValueOnce(page(["s1", "s1"], true))
      .mockResolvedValueOnce(page(["s1", "s2"], false));
    const origin = parseAgreementOrigin("/search?mode=tax&standard_id=x&page=3");
    const { result } = renderHook(() => useReaderMatches(origin, "agr-1"), { wrapper });
    await waitFor(() => expect(result.current.isSuccess).toBe(true));
    expect(mockAuthFetch).toHaveBeenCalledTimes(1);
    expect(result.current.data?.sectionUuids).toEqual(["s1"]);
    expect(result.current.hasNextPage).toBe(true);
    await act(async () => { await result.current.fetchNextPage(); });
    await waitFor(() => expect(result.current.hasNextPage).toBe(false));
    expect(result.current.data?.sectionUuids).toEqual(["s1", "s2"]);
    expect(String(mockAuthFetch.mock.calls[1]![0])).toBe(
      `${API_BASE_URL}/v1/tax-clauses?tax_standard_id=x&agreement_uuid=agr-1&page_size=100&page=2`,
    );
  });

  it("keeps anonymous readers on the first page without implying a complete match list", async () => {
    mockAuthFetch.mockResolvedValueOnce(Response.json({
      results: [{ section_uuid: "s1" }],
      has_next: true,
      access: { tier: "anonymous" },
    }));
    const { result } = renderHook(() => useReaderMatches(ORIGIN, "agr-1"), { wrapper });
    await waitFor(() => expect(result.current.isSuccess).toBe(true));
    expect(result.current.data?.hasMore).toBe(true);
    expect(result.current.hasNextPage).toBe(false);
  });

  it("fails with an ApiError that carries the HTTP status", async () => {
    mockAuthFetch.mockResolvedValue(
      new Response(JSON.stringify({ error: "rate_limited", message: "Slow down" }), {
        status: 429,
        headers: { "Content-Type": "application/json" },
      }),
    );

    const { result } = renderHook(() => useReaderMatches(ORIGIN, "agr-1"), { wrapper });
    await waitFor(() => expect(result.current.isError).toBe(true));

    expect(result.current.error).toBeInstanceOf(ApiError);
    expect(result.current.error).toMatchObject({ status: 429, code: "rate_limited" });
  });
});
