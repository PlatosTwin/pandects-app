// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, renderHook, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { useAgreementQuery, useReaderIndex } from "@/hooks/use-agreement";
import { useAuth } from "@/hooks/use-auth";
import { AuthProvider } from "./AuthContext";

const api = vi.hoisted(() => ({ fetchMe: vi.fn(), logoutSession: vi.fn() }));
vi.mock("@/lib/auth-api", () => api);
vi.mock("@/lib/auth-transport", () => ({ authSessionTransport: () => "cookie" }));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("refreshes the mounted agreement and index when the session changes", async () => {
  const client = new QueryClient();
  let signedIn = false;
  api.fetchMe.mockImplementation(async () => {
    if (!signedIn) throw new Error("Signed out");
    return { user: { id: "u1", email: "member@example.com" } };
  });
  api.logoutSession.mockImplementation(async () => {
    await Promise.resolve();
    signedIn = false;
  });
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({
    xml: signedIn ? "full" : "preview", redacted: !signedIn,
  })));

  const { result } = renderHook(() => ({
    auth: useAuth(),
    text: useAgreementQuery("agreement").agreement?.xml,
    index: useReaderIndex("agreement", null),
  }), {
    wrapper: ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>
        <AuthProvider>{children}</AuthProvider>
      </QueryClientProvider>
    ),
  });
  await waitFor(() => expect(result.current.text).toBe("preview"));
  signedIn = true;
  await act(async () => result.current.auth.refresh());
  await waitFor(() => {
    expect(result.current.text).toBe("full");
    expect(result.current.index).toMatchObject({ redacted: false });
  });
  await act(async () => result.current.auth.logout());
  await waitFor(() => {
    expect(result.current.text).toBe("preview");
    expect(result.current.index).toMatchObject({ redacted: true });
  });
});
