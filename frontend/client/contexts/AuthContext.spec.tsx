// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, renderHook, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { useAgreementQuery, useReaderIndex } from "@/hooks/use-agreement";
import { useAuth } from "@/hooks/use-auth";
import { ApiError } from "@/lib/api/client";
import { keys } from "@/lib/query-keys";
import { AuthProvider } from "./AuthContext";

const api = vi.hoisted(() => ({ fetchMe: vi.fn(), logoutSession: vi.fn() }));
vi.mock("@/lib/auth-api", () => api);
vi.mock("@/lib/auth-transport", () => ({ authSessionTransport: () => "cookie" }));

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.unstubAllGlobals();
  vi.resetAllMocks();
});

function session() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const { result } = renderHook(useAuth, {
    wrapper: ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>
        <AuthProvider>{children}</AuthProvider>
      </QueryClientProvider>
    ),
  });
  return { client, result };
}

const user = { id: "u1", email: "member@example.com" };
const sessionKey = "pandects:session-change";

it.each(["storage", "pageshow"])("keeps account state mounted while %s rechecks the same user", async (source) => {
  api.fetchMe.mockResolvedValueOnce({ user });
  const { client, result } = session();
  const reset = vi.spyOn(client, "resetQueries");
  await waitFor(() => expect(result.current.user).toEqual(user));
  const trigger = () => {
    window.dispatchEvent(source === "storage"
      ? new StorageEvent("storage", { key: sessionKey, newValue: "login:1" })
      : new PageTransitionEvent("pageshow", { persisted: true }));
  };
  let finish!: (response: { user: typeof user }) => void;
  api.fetchMe.mockReturnValueOnce(new Promise(resolve => { finish = resolve; }));
  act(trigger);
  expect(result.current.user).toEqual(user);
  expect(result.current.status).toBe("authenticated");
  await act(async () => finish({ user }));
  expect(reset).not.toHaveBeenCalled();

  api.fetchMe.mockRejectedValueOnce(new ApiError({ status: 503, message: "Unavailable" }));
  await act(async () => trigger());
  expect(result.current.user).toEqual(user);
  expect(result.current.status).toBe("authenticated");
  expect(api.fetchMe).toHaveBeenCalledTimes(3);
});

it("clears a confirmed logout from another tab immediately, even during a stale recheck", async () => {
  api.fetchMe.mockResolvedValueOnce({ user });
  const { result } = session();
  await waitFor(() => expect(result.current.user).toEqual(user));
  let finish!: (response: { user: typeof user }) => void;
  api.fetchMe.mockReturnValueOnce(new Promise(resolve => { finish = resolve; }));
  act(() => { window.dispatchEvent(new PageTransitionEvent("pageshow", { persisted: true })); });
  act(() => { window.dispatchEvent(new StorageEvent("storage", { key: sessionKey, newValue: "logout:2" })); });
  expect(result.current.status).toBe("anonymous");
  expect(result.current.user).toBeNull();
  await act(async () => finish({ user }));
  expect(result.current.user).toBeNull();
  expect(api.fetchMe).toHaveBeenCalledTimes(2);
  expect(api.logoutSession).not.toHaveBeenCalled();
});

it("rechecks a shared cookie after another tab changes accounts and on a restored page", async () => {
  api.fetchMe.mockResolvedValueOnce({ user });
  const { result } = session();
  await waitFor(() => expect(result.current.user).toEqual(user));
  api.fetchMe.mockResolvedValueOnce({ user: { ...user, id: "u2" } });
  await act(async () => { window.dispatchEvent(new StorageEvent("storage", { key: sessionKey })); });
  expect(result.current.user?.id).toBe("u2");
  expect(localStorage.getItem(sessionKey)).toBeNull();
  api.fetchMe.mockRejectedValueOnce(new ApiError({ status: 401, message: "Expired" }));
  await act(async () => { window.dispatchEvent(new PageTransitionEvent("pageshow", { persisted: true })); });
  expect(result.current.status).toBe("anonymous");
  expect(api.logoutSession).not.toHaveBeenCalled();
});

it("ignores a late initial session check after explicit sign-in and sign-out", async () => {
  let finish!: (response: { user: typeof user }) => void;
  api.fetchMe.mockReturnValueOnce(new Promise(resolve => { finish = resolve; }));
  const { result } = session();
  api.fetchMe.mockResolvedValueOnce({ user });
  await act(async () => result.current.refresh());
  const signal = localStorage.getItem(sessionKey);
  expect(signal).toMatch(/^login:/);
  expect(signal).not.toContain(user.email);
  await act(async () => result.current.logout());
  expect(localStorage.getItem(sessionKey)).toMatch(/^logout:/);
  await act(async () => finish({ user }));
  expect(result.current.status).toBe("anonymous");
  expect(result.current.user).toBeNull();
});

it("keeps every tab signed in when logout fails", async () => {
  api.fetchMe.mockResolvedValueOnce({ user });
  api.logoutSession.mockRejectedValueOnce(new Error("offline"));
  const { result } = session();
  await waitFor(() => expect(result.current.user).toEqual(user));
  await act(async () => result.current.logout());
  expect(result.current.user).toEqual(user);
  expect(localStorage.getItem(sessionKey)).toBeNull();
});

it("rechecks an expired session on a private read but leaves transient failures alone", async () => {
  api.fetchMe.mockResolvedValueOnce({ user });
  const { client, result } = session();
  await waitFor(() => expect(result.current.user).toEqual(user));
  const failedRead = (status: number) => client.fetchQuery({
    queryKey: keys.favorites.list(user.id),
    queryFn: () => Promise.reject(new ApiError({ status, message: "Failed" })),
  });
  await act(async () => { await expect(failedRead(503)).rejects.toThrow(); });
  expect(api.fetchMe).toHaveBeenCalledOnce();
  expect(result.current.status).toBe("authenticated");
  api.fetchMe.mockRejectedValueOnce(new ApiError({ status: 401, message: "Expired" }));
  await act(async () => { await expect(failedRead(401)).rejects.toThrow(); });
  expect(result.current.status).toBe("anonymous");
  expect(result.current.user).toBeNull();
});

it.each(["sign out", "delete account"])("refreshes the agreement and index after %s", async (action) => {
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
  if (action === "delete account") {
    signedIn = false;
    act(() => { result.current.auth.logout("account-deleted"); });
    expect(api.logoutSession).not.toHaveBeenCalled();
  } else {
    await act(async () => result.current.auth.logout());
    expect(api.logoutSession).toHaveBeenCalledOnce();
  }
  await waitFor(() => {
    expect(result.current.text).toBe("preview");
    expect(result.current.index).toMatchObject({ redacted: true });
  });
});
