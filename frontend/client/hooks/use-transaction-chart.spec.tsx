// @vitest-environment jsdom
/**
 * A signed-out reader gets a preview of the chart, so the hook waits until
 * the sign-in state is known and keeps one answer for each state.
 */
import { createElement, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const auth = vi.hoisted(() => ({
  status: "loading" as "loading" | "unavailable" | "anonymous" | "authenticated",
}));
vi.mock("@/hooks/use-auth", () => ({
  useAuth: () => ({ status: auth.status }),
}));
vi.mock("@/lib/api/client", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/api/client")>()),
  apiGet: vi.fn(),
}));

import { apiGet } from "@/lib/api/client";
import { useTransactionChart } from "@/hooks/use-transaction-chart";

const mockApiGet = vi.mocked(apiGet);
const UUID = "fd3a5351-fcb4-5a47-8635-76b0aafe998d";

function createWrapper() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return ({ children }: { children: ReactNode }) =>
    createElement(QueryClientProvider, { client: queryClient }, children);
}

afterEach(() => {
  mockApiGet.mockReset();
  auth.status = "loading";
});

describe("useTransactionChart", () => {
  it("asks again for the whole chart once the reader signs in", async () => {
    mockApiGet.mockImplementation(async () => ({
      is_redacted: auth.status !== "authenticated",
    }));
    const { result, rerender } = renderHook(
      () => useTransactionChart(UUID, true),
      { wrapper: createWrapper() },
    );

    // Nothing is asked while the sign-in state is not known.
    expect(mockApiGet).not.toHaveBeenCalled();
    auth.status = "unavailable";
    rerender();
    expect(mockApiGet).not.toHaveBeenCalled();

    auth.status = "anonymous";
    rerender();
    await waitFor(() =>
      expect(result.current.data).toEqual({ is_redacted: true }),
    );

    auth.status = "authenticated";
    rerender();
    await waitFor(() =>
      expect(result.current.data).toEqual({ is_redacted: false }),
    );
    expect(mockApiGet).toHaveBeenCalledTimes(2);
  });
});
