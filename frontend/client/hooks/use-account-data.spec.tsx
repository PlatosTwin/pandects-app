// @vitest-environment jsdom
import { createElement, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/hooks/use-toast", () => ({ toast: vi.fn() }));

import { toast } from "@/hooks/use-toast";
import { useAccountData } from "./use-account-data";

const KEY = {
  id: "k1",
  name: "laptop",
  prefix: "pdx_aaaa",
  created_at: "2026-11-01T10:00:00Z",
  last_used_at: null,
  revoked_at: null,
};

let calls: string[];
let keyList: (typeof KEY)[];
let failKeys: boolean;
let failUsage: boolean;
let client: QueryClient;

function wrapper({ children }: { children: ReactNode }) {
  return createElement(QueryClientProvider, { client }, children);
}

beforeEach(() => {
  client = new QueryClient();
  calls = [];
  keyList = [KEY];
  failKeys = false;
  failUsage = false;
  vi.mocked(toast).mockClear();
  vi.stubGlobal("window", globalThis);
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input).replace(/^https?:\/\/[^/]+/, "");
      if (url.endsWith("/csrf")) return new Response("{}");
      calls.push(`${(init?.method ?? "GET").toUpperCase()} ${url}`);
      const down = url.startsWith("/v1/auth/usage") ? failUsage : failKeys;
      if (down) {
        return new Response(JSON.stringify({ error: "down" }), {
          status: 500,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.startsWith("/v1/auth/usage")) {
        const gone = url.includes("api_key_id=") && !keyList.some((k) => url.includes(k.id));
        return new Response(JSON.stringify(gone ? { error: "not_found" } : { total: 3, by_day: [] }), {
          status: gone ? 404 : 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ keys: keyList }), {
        headers: { "Content-Type": "application/json" },
      });
    }),
  );
});

afterEach(() => {
  cleanup();
  client.clear();
  vi.unstubAllGlobals();
});

/** Fire a window focus event, then let the refetch it starts settle. */
async function focusAndSettle() {
  await act(async () => {
    window.dispatchEvent(new Event("focus"));
    await new Promise((resolve) => setTimeout(resolve, 20));
  });
}

function accountQueryCount() {
  return client.getQueryCache().findAll({ queryKey: ["account"] }).length;
}

describe("useAccountData", () => {
  it("loads keys, then usage for the chosen key", async () => {
    const { result } = renderHook(
      () => useAccountData({ userId: "u1", period: "1w", keyFilter: "k1" }),
      { wrapper },
    );
    await waitFor(() => expect(result.current.loaded).toBe(true));
    expect(calls).toEqual(["GET /v1/auth/api-keys", "GET /v1/auth/usage?period=1w&api_key_id=k1"]);
    expect(result.current.usageTotal).toBe(3);
  });

  it("reloads keys before usage, and never asks usage for a key that is gone", async () => {
    const { result } = renderHook(
      () => useAccountData({ userId: "u1", period: "1w", keyFilter: "k1" }),
      { wrapper },
    );
    await waitFor(() => expect(result.current.loaded).toBe(true));
    calls = [];
    keyList = [];

    await act(async () => {
      await result.current.invalidate();
    });

    expect(calls[0]).toBe("GET /v1/auth/api-keys");
    expect(calls.filter((c) => c.includes("api_key_id"))).toEqual([]);
    expect(calls).toContain("GET /v1/auth/usage?period=1w");
    // React Query tells observers on its next tick.
    await waitFor(() => expect(result.current.usageKeyFilter).toBe("all"));
    expect(result.current.error).toBeNull();
  });

  it("loads nothing when signed out", async () => {
    const { result } = renderHook(
      () => useAccountData({ userId: null, period: "1m", keyFilter: "all" }),
      { wrapper },
    );
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 10));
    });
    expect(calls).toEqual([]);
    expect(result.current).toMatchObject({ apiKeys: [], usageTotal: 0, loaded: false, error: null });
  });

  it("toasts a failed keys load once, even when focus refetches keep failing", async () => {
    failKeys = true;
    const { result } = renderHook(
      () => useAccountData({ userId: "u1", period: "1w", keyFilter: "all" }),
      { wrapper },
    );
    await waitFor(() => expect(result.current.error).not.toBeNull());
    await focusAndSettle();
    await focusAndSettle();
    await focusAndSettle();

    expect(calls.filter((c) => c === "GET /v1/auth/api-keys").length).toBe(4);
    expect(toast).toHaveBeenCalledTimes(1);
    expect(toast).toHaveBeenCalledWith(expect.objectContaining({ title: "Failed to load account" }));
  });

  it("toasts a failed usage load once, even when focus refetches keep failing", async () => {
    failUsage = true;
    const { result } = renderHook(
      () => useAccountData({ userId: "u1", period: "1w", keyFilter: "all" }),
      { wrapper },
    );
    await waitFor(() => expect(result.current.error).not.toBeNull());
    await new Promise((resolve) => setTimeout(resolve, 1300));
    await focusAndSettle();
    await focusAndSettle();
    await focusAndSettle();

    expect(calls.filter((c) => c.startsWith("GET /v1/auth/usage")).length).toBeGreaterThan(1);
    expect(toast).toHaveBeenCalledTimes(1);
    expect(toast).toHaveBeenCalledWith(expect.objectContaining({ title: "Failed to load usage" }));
  });

  it("keeps nothing in the cache after the page closes", async () => {
    const { result, unmount } = renderHook(
      () => useAccountData({ userId: "u1", period: "1w", keyFilter: "k1" }),
      { wrapper },
    );
    await waitFor(() => expect(result.current.loaded).toBe(true));
    expect(accountQueryCount()).toBeGreaterThan(0);

    unmount();
    await waitFor(() => expect(accountQueryCount()).toBe(0));
  });
});
