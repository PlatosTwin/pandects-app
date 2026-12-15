// @vitest-environment jsdom
import { createElement, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook, waitFor } from "@testing-library/react";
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
          total_count: 1,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const { result } = renderHook(() => useReaderMatches(ORIGIN, "agr-1"), { wrapper });
    await waitFor(() => expect(result.current.isSuccess).toBe(true));

    expect(result.current.data).toEqual({ sectionUuids: ["s1", "s2"], totalCount: 2 });
    const [url, init] = mockAuthFetch.mock.calls[0]!;
    expect(String(url)).toBe(
      `${API_BASE_URL}/v1/sections?standard_id=x&agreement_uuid=agr-1&page_size=100&include_dump=false`,
    );
    expect(init?.method).toBe("GET");
    expect(init?.signal).toBeInstanceOf(AbortSignal);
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
