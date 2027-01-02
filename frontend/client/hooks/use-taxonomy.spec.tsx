// @vitest-environment jsdom
import { QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, renderHook } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { authFetch } from "@/lib/auth-fetch";
import { createQueryClient } from "@/lib/query-client";
import { useTaxonomyCounts } from "./use-taxonomy";

vi.mock("@/lib/auth-fetch", () => ({ authFetch: vi.fn() }));

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

it("keeps loading through a few 503s while the server still counts", async () => {
  vi.useFakeTimers();
  const busy = async () => new Response(null, { status: 503, headers: { "Retry-After": "5" } });
  vi.mocked(authFetch)
    .mockImplementationOnce(busy)
    .mockImplementationOnce(busy)
    .mockImplementationOnce(busy)
    .mockImplementation(async () => Response.json({ counts: { "ma.mae": 2 } }));
  const client = createQueryClient();
  const { result } = renderHook(() => useTaxonomyCounts(), {
    wrapper: ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    ),
  });

  await act(() => vi.advanceTimersByTimeAsync(6_000));
  expect(result.current).toEqual({ counts: null, isLoading: true, error: null });
  await act(() => vi.advanceTimersByTimeAsync(15_000));
  expect(result.current).toEqual({ counts: { "ma.mae": 2 }, isLoading: false, error: null });
  expect(authFetch).toHaveBeenCalledTimes(4);
});
