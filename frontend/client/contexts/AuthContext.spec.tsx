// @vitest-environment jsdom
import { onlineManager, QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { act, cleanup, renderHook, waitFor } from "@testing-library/react";
import { lazy, Suspense, useEffect, type ComponentType, type ReactNode } from "react";
import { renderToString } from "react-dom/server";
import { afterEach, expect, it, onTestFinished, vi } from "vitest";
import { BrowserRouter, Link, MemoryRouter, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { ReaderBackLink } from "@/components/reader/ReaderBackLink";
import { buildAgreementHref, parseAgreementOrigin } from "@/lib/agreement-links";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { AgreementReader } from "@/components/AgreementReader";
import { AppLayout } from "@/components/AppLayout";
import { AccountAccess } from "@/components/auth/AccountAccess";
import { fetchAgreementMetadataBatch, fetchSectionDetailsBatch } from "@/components/favorites/api";
import { ProtectedRoute } from "@/components/auth/ProtectedRoute";
import { Toaster } from "@/components/ui/toaster";
import { useAgreementQuery, useReaderIndex } from "@/hooks/use-agreement";
import { useAuth } from "@/hooks/use-auth";
import { useDraftOwner } from "@/hooks/use-draft-owner";
import { ApiError } from "@/lib/api/client";
import { patchFavorite } from "@/lib/favorites-api";
import { clearSessionToken, setSessionToken } from "@/lib/auth-session";
import { keys } from "@/lib/query-keys";
import { watchUnsavedText } from "@/lib/unsaved-text";
import { useSearchState } from "@/pages/search/use-search-state";
import { loadRecentSearches } from "@/pages/search/search-ui";
import Search from "@/pages/Search";
import Favorites from "@/pages/Favorites";
import { FavoritesProvider } from "@/contexts/FavoritesContext";
import { AuthProvider } from "./AuthContext";

const api = vi.hoisted(() => ({ fetchMe: vi.fn(), logoutSession: vi.fn(), prewarmAuthBackend: vi.fn() }));
// It has its own spec, and would add a request here.
vi.mock("@/components/reader/AboutAgreement", () => ({ AboutAgreement: () => null }));
vi.mock("@/lib/session-api", () => api);
const mode = vi.hoisted(() => ({ transport: "cookie" }));
vi.mock("@/lib/auth-transport", () => ({ authSessionTransport: () => mode.transport }));

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  mode.transport = "cookie";
  clearSessionToken();
  localStorage.clear();
  sessionStorage.clear();
  history.replaceState(null, "", "/");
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

function changeTab(action = "login") {
  window.dispatchEvent(new StorageEvent("storage", { key: sessionKey, newValue: action + ":1" }));
}

it.each(["focus", "online", "manual"])("pauses private actions and restores the same draft after %s", async (trigger) => {
  api.fetchMe.mockResolvedValueOnce({ user }).mockRejectedValueOnce(new TypeError("offline"));
  render(
    <QueryClientProvider client={new QueryClient()}>
      <AuthProvider><input aria-label="Draft" /></AuthProvider>
    </QueryClientProvider>,
  );
  await waitFor(() => expect(api.fetchMe).toHaveBeenCalledOnce());
  const draft = screen.getByRole("textbox");
  fireEvent.change(draft, { target: { value: "unsaved" } });
  await act(async () => changeTab());
  expect(screen.queryByRole("textbox")).toBeNull();
  const retry = await screen.findByRole("button", { name: "Try again" });
  api.fetchMe.mockResolvedValueOnce({ user });
  await act(async () => {
    if (trigger === "manual") fireEvent.click(retry);
    else window.dispatchEvent(new Event(trigger));
    window.dispatchEvent(new Event("focus"));
  });
  expect(screen.getByRole("textbox")).toBe(draft);
  expect((draft as HTMLInputElement).value).toBe("unsaved");
  expect(api.fetchMe).toHaveBeenCalledTimes(3);
});

it.each([null, "previous"])("isolates searches after a failed account switch from %s", async (previous) => {
  if (previous) api.fetchMe.mockResolvedValueOnce({ user: { ...user, id: previous } });
  else api.fetchMe.mockRejectedValueOnce(new ApiError({ status: 401, message: "Guest" }));
  api.fetchMe.mockRejectedValueOnce(new TypeError("offline")).mockResolvedValueOnce({ user });
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({
    results: [], access: { tier: "user" }, page: 1, page_size: 25, total_count: 0, total_pages: 0,
  })));
  const client = new QueryClient();
  const { result } = renderHook(() => ({ auth: useAuth(), search: useSearchState({}, false) }), {
    wrapper: ({ children }) => (
      <QueryClientProvider client={client}>
        <AuthProvider><MemoryRouter initialEntries={["/search"]}>{children}</MemoryRouter></AuthProvider>
      </QueryClientProvider>
    ),
  });
  await waitFor(() => expect(result.current.auth.status).toBe(previous ? "authenticated" : "anonymous"));
  act(() => result.current.search.patchFilters({ target: ["Acme"] }));
  await act(async () => changeTab());
  if (!previous) expect(result.current.auth.status).toBe("unavailable");
  await act(async () => { window.dispatchEvent(new Event("online")); });
  expect(result.current.auth.user).toEqual(user);
  await waitFor(() => expect(result.current.search.active.access.tier).toBe("user"));
  expect(loadRecentSearches(previous)).toEqual([]);
  expect(loadRecentSearches(user.id)).toEqual([]);
  act(() => result.current.search.onKeywordSubmit("private deal", "phrase"));
  expect(loadRecentSearches(user.id)[0]?.search).toContain("q=private+deal");
  expect(loadRecentSearches(previous)).toEqual([]);
});

it("drops the old account's form if another user takes over the tab", async () => {
  api.fetchMe.mockResolvedValueOnce({ user }).mockRejectedValueOnce(new TypeError("offline"))
    .mockResolvedValueOnce({ user: { ...user, id: "u2" } });
  function Draft() {
    const { user: current } = useAuth();
    return current && <input aria-label={current.id} />;
  }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <AuthProvider><MemoryRouter><ProtectedRoute><Draft /></ProtectedRoute></MemoryRouter></AuthProvider>
    </QueryClientProvider>,
  );
  fireEvent.change(await screen.findByLabelText("u1"), { target: { value: "private" } });
  await act(async () => changeTab());
  await act(async () => { window.dispatchEvent(new Event("online")); });
  expect((screen.getByLabelText("u2") as HTMLInputElement).value).toBe("");
});

it("keeps an unavailable session distinct from a guest and reports failed sign-in checks", async () => {
  const offline = new TypeError("offline");
  api.fetchMe.mockRejectedValueOnce(offline);
  const { result } = session();
  await waitFor(() => expect(result.current.status).toBe("unavailable"));
  api.fetchMe.mockRejectedValueOnce(offline);
  await act(async () => { await expect(result.current.refresh()).rejects.toBe(offline); });
  expect(result.current.status).toBe("unavailable");
  expect(localStorage.getItem(sessionKey)).toMatch(/^login:/);
  const expired = new ApiError({status: 401, message: "Expired"});
  api.fetchMe.mockRejectedValueOnce(expired);
  await act(async () => { await expect(result.current.refresh()).rejects.toBe(expired); });
  expect(result.current.status).toBe("anonymous");
});

const offline = new TypeError("offline");
const guest = new ApiError({ status: 401, message: "Guest" });
const settle = (ms = 0) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });
const returnToTab = () => {
  document.dispatchEvent(new Event("visibilitychange"));
  window.dispatchEvent(new Event("focus"));
};

it.each([
  ["online", () => window.dispatchEvent(new Event("online"))],
  ["focus", () => window.dispatchEvent(new Event("focus"))],
  ["a visible tab", () => document.dispatchEvent(new Event("visibilitychange"))],
  ["a restored page", () => window.dispatchEvent(new PageTransitionEvent("pageshow", { persisted: true }))],
])("restores the member with one request on %s after the first check failed", async (_, trigger) => {
  vi.useFakeTimers();
  api.fetchMe.mockRejectedValueOnce(offline);
  const { result } = session();
  await settle();
  expect(result.current.status).toBe("unavailable");
  let answer!: () => void;
  api.fetchMe.mockReturnValueOnce(new Promise(resolve => { answer = () => resolve({ user }); }));
  act(() => { trigger(); returnToTab(); window.dispatchEvent(new Event("online")); });
  // Nothing on the page changes until the answer.
  expect(result.current.status).toBe("unavailable");
  // The timer must not add a request to the one that waits.
  await settle(10_000);
  expect(api.fetchMe).toHaveBeenCalledTimes(2);
  await act(async () => answer());
  expect(result.current).toMatchObject({ status: "authenticated", user });
  await settle(120_000);
  act(returnToTab);
  expect(api.fetchMe).toHaveBeenCalledTimes(2);
});

it.each([
  ["a network error", offline, 5_000],
  ["503", new ApiError({ status: 503, message: "Down" }), 5_000],
  ["429", new ApiError({ status: 429, message: "Too many requests" }), 60_000],
])("checks once more by itself after %s, and then waits for an event", async (_, failure, delay) => {
  vi.useFakeTimers();
  api.fetchMe.mockRejectedValue(failure);
  const { result } = session();
  await settle();
  await settle(delay - 1);
  expect(api.fetchMe).toHaveBeenCalledOnce();
  await settle(1);
  expect(api.fetchMe).toHaveBeenCalledTimes(2);
  await settle(300_000);
  expect(api.fetchMe).toHaveBeenCalledTimes(2);
  expect(result.current.status).toBe("unavailable");
  api.fetchMe.mockResolvedValue({ user });
  await act(async () => returnToTab());
  expect(result.current.user).toEqual(user);
  expect(api.fetchMe).toHaveBeenCalledTimes(3);
});

it("makes one request for focus events in quick succession, also when each check fails at once", async () => {
  vi.useFakeTimers();
  api.fetchMe.mockRejectedValue(offline);
  session();
  await settle();
  for (let event = 0; event < 5; event++) {
    act(returnToTab);
    await settle(100);
  }
  expect(api.fetchMe).toHaveBeenCalledTimes(2);
  await settle(1_000);
  await act(async () => returnToTab());
  expect(api.fetchMe).toHaveBeenCalledTimes(3);
});

it("does not check a hidden tab on a visibility change", async () => {
  vi.useFakeTimers();
  api.fetchMe.mockRejectedValue(offline);
  session();
  await settle();
  const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true);
  await act(async () => { document.dispatchEvent(new Event("visibilitychange")); });
  hidden.mockRestore();
  expect(api.fetchMe).toHaveBeenCalledOnce();
});

it.each(["the first check", "a later check"])("makes no more checks once %s says signed out", async (which) => {
  vi.useFakeTimers();
  if (which === "a later check") api.fetchMe.mockRejectedValueOnce(offline);
  api.fetchMe.mockRejectedValue(guest);
  const { result } = session();
  await settle();
  if (which === "a later check") await act(async () => returnToTab());
  const calls = api.fetchMe.mock.calls.length;
  expect(result.current.status).toBe("anonymous");
  await settle(120_000);
  await act(async () => { returnToTab(); window.dispatchEvent(new Event("online")); });
  expect(api.fetchMe).toHaveBeenCalledTimes(calls);
  expect(result.current.status).toBe("anonymous");
});

it("ignores its own late answer after another tab signs out", async () => {
  vi.useFakeTimers();
  api.fetchMe.mockRejectedValueOnce(offline);
  const { result } = session();
  await settle();
  let answer!: () => void;
  api.fetchMe.mockReturnValueOnce(new Promise(resolve => { answer = () => resolve({ user }); }));
  act(returnToTab);
  act(() => changeTab("logout"));
  await act(async () => answer());
  await settle(120_000);
  expect(result.current).toMatchObject({ status: "anonymous", user: null });
  expect(api.fetchMe).toHaveBeenCalledTimes(2);
});

it("keeps typed text and loaded data when its own check recovers, and loads what failed", async () => {
  vi.useFakeTimers();
  api.fetchMe.mockRejectedValueOnce(offline).mockResolvedValueOnce({ user });
  const client = new QueryClient();
  const failing = vi.fn().mockRejectedValueOnce(offline).mockResolvedValue("full");
  const loaded = vi.fn().mockResolvedValue("full");
  function Page() {
    const options = { retry: false, meta: { dependsOnAccess: true } };
    const first = useQuery({ queryKey: ["loaded"], queryFn: loaded, ...options });
    const second = useQuery({ queryKey: ["failed"], queryFn: failing, ...options });
    const draft = useDraftOwner();
    return <><input key={draft} aria-label="Draft" /><output>{`${first.data} ${second.data}`}</output></>;
  }
  render(<QueryClientProvider client={client}><AuthProvider><Page /></AuthProvider></QueryClientProvider>);
  await settle();
  const draft = screen.getByRole("textbox");
  fireEvent.change(draft, { target: { value: "unsent" } });
  expect(screen.getByRole("status").textContent).toBe("full undefined");
  await settle(5_000);
  await settle(10);
  expect(api.fetchMe).toHaveBeenCalledTimes(2);
  expect(screen.getByRole("status").textContent).toBe("full full");
  expect(screen.getByRole("textbox")).toBe(draft);
  expect(draft).toHaveProperty("value", "unsent");
  expect(loaded).toHaveBeenCalledOnce();
});

it("loads all data again when another tab signs in after the first check failed", async () => {
  vi.useFakeTimers();
  api.fetchMe.mockRejectedValueOnce(offline).mockRejectedValueOnce(offline).mockResolvedValueOnce({ user });
  const { client, result } = session();
  await settle();
  client.setQueryDefaults(["agreement"], { meta: { dependsOnAccess: true } });
  await client.fetchQuery({ queryKey: ["agreement"], queryFn: () => "preview" });
  await act(async () => changeTab());
  await act(async () => returnToTab());
  expect(result.current.user).toEqual(user);
  expect(client.getQueryData(["agreement"])).toBeUndefined();
});

it("leaves a failed check after a sign-in to the sign-in page", async () => {
  vi.useFakeTimers();
  api.fetchMe.mockRejectedValueOnce(guest).mockRejectedValueOnce(offline);
  const { result } = session();
  await settle();
  await act(async () => { await expect(result.current.refresh()).rejects.toBe(offline); });
  await settle(120_000);
  await act(async () => returnToTab());
  expect(result.current.status).toBe("unavailable");
  expect(api.fetchMe).toHaveBeenCalledTimes(2);
});

/** A check that takes as long as a real one, so React commits the states between. */
const answerLater = (error: Error) => () => new Promise((_, reject) => { setTimeout(() => reject(error), 200); });
const steps = async (ms: number) => { for (let at = 0; at < ms; at += 100) await settle(100); };

it.each([
  ["signed out", guest],
  ["unknown", offline],
])("makes one timed check after another tab signs in during an outage, when this tab was %s", async (_, first) => {
  vi.useFakeTimers();
  api.fetchMe.mockImplementationOnce(answerLater(first))
    .mockImplementation(answerLater(new ApiError({ status: 503, message: "Down" })));
  const alerts = vi.fn();
  function Alert() {
    const { status } = useAuth();
    useEffect(() => { if (status === "unavailable") alerts(); }, [status]);
    return null;
  }
  render(<QueryClientProvider client={new QueryClient()}><AuthProvider><Alert /></AuthProvider></QueryClientProvider>);
  await steps(1_000);
  alerts.mockClear();
  act(() => changeTab());
  await steps(60_000);
  expect(api.fetchMe).toHaveBeenCalledTimes(3);
  expect(alerts.mock.calls.length).toBeLessThanOrEqual(1);
});

it("makes one timed check after a check on online fails, and no more", async () => {
  vi.useFakeTimers();
  api.fetchMe.mockImplementation(answerLater(offline));
  session();
  await steps(20_000);
  expect(api.fetchMe).toHaveBeenCalledTimes(2);
  act(() => { window.dispatchEvent(new Event("online")); });
  await steps(1_000);
  expect(api.fetchMe).toHaveBeenCalledTimes(3);
  await steps(120_000);
  expect(api.fetchMe).toHaveBeenCalledTimes(4);
  await steps(1_000);
  act(returnToTab);
  await steps(120_000);
  expect(api.fetchMe).toHaveBeenCalledTimes(5);
});

it.each([
  ["a member", () => Promise.resolve({ user }), "preview"],
  ["signed out", () => Promise.reject(guest), "full"],
])("drops the old text of a restored page whose first check failed, once the answer is %s", async (_, answer, text) => {
  vi.useFakeTimers();
  api.fetchMe.mockRejectedValue(offline);
  const { client } = session();
  await settle();
  client.setQueryDefaults(["agreement"], { meta: { dependsOnAccess: true } });
  await client.fetchQuery({ queryKey: ["agreement"], queryFn: () => text });
  api.fetchMe.mockImplementation(answer);
  await act(async () => { window.dispatchEvent(new PageTransitionEvent("pageshow", { persisted: true })); });
  expect(client.getQueryData(["agreement"])).toBeUndefined();
});

it("loads the text again, and keeps the place, when the page's own retry says signed out", async () => {
  vi.useFakeTimers();
  api.fetchMe.mockRejectedValueOnce(offline).mockRejectedValue(guest);
  const texts: string[] = [];
  const read = vi.fn().mockResolvedValueOnce("full").mockResolvedValue("preview");
  function Page() {
    texts.push(String(useQuery({ queryKey: ["text"], queryFn: read, meta: { dependsOnAccess: true } }).data));
    return null;
  }
  render(<QueryClientProvider client={new QueryClient()}><AuthProvider><Page /></AuthProvider></QueryClientProvider>);
  await settle(10);
  await act(async () => returnToTab());
  await settle(10);
  expect([...new Set(texts)]).toEqual(["undefined", "full", "preview"]);
  expect(texts.lastIndexOf("undefined")).toBeLessThan(texts.indexOf("full"));
});

it.each([
  ["keeps the results that a guest got already", "anonymous", 1],
  ["loads results with a member's rights again", "api_key", 2],
])("%s when the page's own retry says signed out", async (_name, tier, reads) => {
  vi.useFakeTimers();
  api.fetchMe.mockRejectedValueOnce(offline).mockRejectedValue(guest);
  const read = vi.fn().mockResolvedValue({ access: { tier } });
  function Page() {
    useQuery({ queryKey: ["results"], queryFn: read, meta: { dependsOnAccess: true } });
    return null;
  }
  render(<QueryClientProvider client={new QueryClient()}><AuthProvider><Page /></AuthProvider></QueryClientProvider>);
  await settle(10);
  await act(async () => returnToTab());
  await settle(10);
  expect(read).toHaveBeenCalledTimes(reads);
});

it.each([
  ["a member", () => Promise.resolve({ user }), "u1"],
  ["signed out", () => Promise.reject(guest), "anonymous"],
  ["another failure", () => Promise.reject(offline), "unavailable"],
])("keeps the server HTML of a page that still loads when its own retry answers (%s)", async (_, answer, state) => {
  api.fetchMe.mockRejectedValueOnce(offline).mockImplementation(answer);
  let load!: () => void;
  let seen = "";
  const Text = () => {
    const { user: current, status } = useAuth();
    useEffect(() => { seen = current?.id ?? status; });
    return <output>Text to read</output>;
  };
  const code = new Promise<{ default: typeof Text }>((resolve) => { load = () => resolve({ default: Text }); });
  const Late = lazy(() => code);
  // Like the app's layout, this reads the session outside the part that still loads.
  const Layout = ({ page: Page }: { page: ComponentType }) => {
    useAuth();
    return <Suspense fallback="Loading"><Page /></Suspense>;
  };
  const page = (Page: ComponentType) => (
    <QueryClientProvider client={new QueryClient()}>
      <AuthProvider><Layout page={Page} /></AuthProvider>
    </QueryClientProvider>
  );
  const container = document.createElement("div");
  container.innerHTML = renderToString(page(Text));
  document.body.append(container);
  const served = container.querySelector("output");
  render(page(Late), { container, hydrate: true });
  await act(async () => {});
  await act(async () => { window.dispatchEvent(new Event("online")); });
  expect(api.fetchMe).toHaveBeenCalledTimes(2);
  expect(container.textContent).toBe("Text to read");
  await act(async () => load());
  expect(container.querySelector("output")).toBe(served);
  expect(seen).toBe(state);
});

it("keeps the protected URL on a temporary failure and retries only the session check", async () => {
  const path = "/account?tab=keys#usage";
  function Location() {
    const { pathname, search, hash } = useLocation();
    return <output>{pathname + search + hash}</output>;
  }
  api.fetchMe.mockRejectedValueOnce(new ApiError({ status: 503, message: "Offline" }))
    .mockResolvedValueOnce({user});
  render(
    <QueryClientProvider client={new QueryClient()}>
      <AuthProvider>
        <MemoryRouter initialEntries={[path]}>
          <Location />
          <Routes>
            <Route path="/account" element={<ProtectedRoute>Account details</ProtectedRoute>} />
            <Route path="/login" element="Please sign in" />
          </Routes>
        </MemoryRouter>
      </AuthProvider>
    </QueryClientProvider>,
  );
  const retry = await screen.findByRole("button", {name: "Try again"});
  expect(screen.getByRole("alert").textContent).toMatch(/session/i);
  expect(screen.queryByText("Account details")).toBeNull();
  expect(screen.getByText(path)).toBeDefined();
  fireEvent.click(retry);
  await screen.findByText("Account details");
  expect(screen.getByText(path)).toBeDefined();
  expect(api.fetchMe).toHaveBeenCalledTimes(2);
  expect(localStorage.getItem(sessionKey)).toBeNull();
});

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

async function pageWithRefusedWrite() {
  api.fetchMe.mockResolvedValueOnce({ user });
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({ error: "unauthorized", message: "Sign in." }, { status: 401 })));
  history.replaceState(null, "", "/favorites?tab=notes#n1");
  const client = new QueryClient();
  render(
    <QueryClientProvider client={client}>
      <AuthProvider>
        <MemoryRouter initialEntries={["/favorites"]}>
          <Routes>
            <Route path="/favorites" element={<ProtectedRoute><input aria-label="Note" /></ProtectedRoute>} />
            <Route path="/login" element={<p>Login page</p>} />
          </Routes>
        </MemoryRouter>
        <Toaster />
      </AuthProvider>
    </QueryClientProvider>,
  );
  await act(async () => {});
  const note = screen.getByLabelText("Note");
  fireEvent.change(note, { target: { value: "unsaved" } });
  return {
    client,
    note,
    write: () => act(async () => { await expect(patchFavorite("f", { note: "unsaved" })).rejects.toThrow(); }),
  };
}

it.each(["u1", "u2"])("keeps the page and its text after a write finds the session ended, for its owner only (%s)", async (next) => {
  const { note, write } = await pageWithRefusedWrite();
  api.fetchMe.mockRejectedValue(new ApiError({ status: 401, message: "Expired" }));
  await write();
  expect(screen.queryByText("Login page")).toBeNull();
  expect(screen.getByLabelText("Note")).toBe(note);
  expect(note).toHaveProperty("value", "unsaved");
  expect(screen.getByText("Your session ended")).toBeTruthy();
  const signIn = screen.getByRole("link", { name: /Sign in again/ });
  expect(signIn.getAttribute("href")).toBe("/login?next=%2Ffavorites%3Ftab%3Dnotes%23n1");
  expect(signIn.getAttribute("target")).toBe("_blank");
  // A restored page or a second failed save must not discard the text either.
  await act(async () => { window.dispatchEvent(new PageTransitionEvent("pageshow", { persisted: true })); });
  await write();
  expect(screen.getByLabelText("Note")).toBe(note);

  api.fetchMe.mockResolvedValue({ user: { ...user, id: next } });
  await act(async () => changeTab());
  expect(screen.getByLabelText("Note")).toHaveProperty("value", next === "u1" ? "unsaved" : "");
  expect(screen.queryByText("Your session ended")).toBeNull();
});

it.each(["u1", "u2"])("clears the session message after a sign-in whose check takes longer than one update (%s)", async (next) => {
  const { write } = await pageWithRefusedWrite();
  api.fetchMe.mockRejectedValue(new ApiError({ status: 401, message: "Expired" }));
  await write();
  expect(screen.getByText("Your session ended")).toBeTruthy();
  let answer!: () => void;
  api.fetchMe.mockReturnValue(new Promise(resolve => { answer = () => resolve({ user: { ...user, id: next } }); }));
  // The hidden page disconnects the toaster while the check is pending.
  await act(async () => changeTab());
  expect(screen.getByText("Checking your session…")).toBeTruthy();
  await act(async () => answer());
  expect(screen.getByLabelText("Note")).toBeTruthy();
  expect(screen.queryByText("Your session ended")).toBeNull();
});

it.each([503, 200])("keeps the account when a write is refused but the session check answers %s", async (status) => {
  const { note, write } = await pageWithRefusedWrite();
  if (status === 200) api.fetchMe.mockResolvedValue({ user });
  else api.fetchMe.mockRejectedValue(new ApiError({ status, message: "Down" }));
  await write();
  expect(screen.getByLabelText("Note")).toBe(note);
  expect(screen.queryByText("Your session ended")).toBeNull();
  expect(api.fetchMe).toHaveBeenCalledTimes(2);
});

it("does not offer a new-tab sign-in when the token lives in this tab only", async () => {
  mode.transport = "bearer";
  setSessionToken("token");
  const { write } = await pageWithRefusedWrite();
  api.fetchMe.mockRejectedValue(new ApiError({ status: 401, message: "Expired" }));
  await write();
  expect(screen.queryByText("Your session ended")).toBeNull();
});

it("does not count a read sent as POST as a refused change", async () => {
  const { note } = await pageWithRefusedWrite();
  api.fetchMe.mockRejectedValue(new ApiError({ status: 401, message: "Expired" }));
  await act(async () => {
    await fetchAgreementMetadataBatch(["a"]);
    await fetchSectionDetailsBatch(["s"]);
  });
  expect(fetch).toHaveBeenCalled();
  expect(api.fetchMe).toHaveBeenCalledOnce();
  expect(screen.getByLabelText("Note")).toBe(note);
  expect(screen.queryByText("Your session ended")).toBeNull();
});

it.each([
  ["503", new ApiError({ status: 503, message: "Down" })],
  ["network error", new TypeError("offline")],
])("forgets a refused change after a failed check (%s), so a later private read goes to sign-in", async (_, failure) => {
  const { client, write } = await pageWithRefusedWrite();
  api.fetchMe.mockRejectedValue(failure);
  await write();
  api.fetchMe.mockRejectedValue(new ApiError({ status: 401, message: "Expired" }));
  await act(async () => {
    await expect(client.fetchQuery({
      queryKey: keys.favorites.list(user.id), retry: false,
      queryFn: () => Promise.reject(new ApiError({ status: 401, message: "Expired" })),
    })).rejects.toThrow();
  });
  expect(screen.getByText("Login page")).toBeTruthy();
  expect(screen.queryByText("Your session ended")).toBeNull();
});

it("keeps the page when a private read fails after the session message", async () => {
  const { client, note, write } = await pageWithRefusedWrite();
  api.fetchMe.mockRejectedValue(new ApiError({ status: 401, message: "Expired" }));
  await write();
  api.fetchMe.mockRejectedValueOnce(new ApiError({ status: 503, message: "Down" }));
  for (let read = 0; read < 2; read++) {
    await act(async () => {
      await expect(client.fetchQuery({
        queryKey: keys.favorites.list(user.id), retry: false,
        queryFn: () => Promise.reject(new ApiError({ status: 401, message: "Expired" })),
      })).rejects.toThrow();
    });
  }
  expect(screen.getByLabelText("Note")).toBe(note);
  expect(screen.getByText("Your session ended")).toBeTruthy();
});

const refusedRead = (client: QueryClient) => act(async () => {
  await expect(client.fetchQuery({
    queryKey: keys.favorites.list(user.id), retry: false,
    queryFn: () => Promise.reject(new ApiError({ status: 401, message: "Expired" })),
  })).rejects.toThrow();
});

it.each(["cookie", "bearer"])("keeps a page with unsaved text when a read finds the session ended, with %s sign-in", async (transport) => {
  mode.transport = transport;
  if (transport === "bearer") setSessionToken("token");
  const stop = watchUnsavedText(() => true);
  onTestFinished(stop);
  const { client, write } = await pageWithRefusedWrite();
  api.fetchMe.mockRejectedValue(new ApiError({ status: 401, message: "Expired" }));
  await refusedRead(client);
  // A new tab cannot sign in a tab that holds its token in memory.
  if (transport === "bearer") {
    expect(screen.getByText("Login page")).toBeTruthy();
    return;
  }
  expect(screen.getByLabelText("Note")).toHaveProperty("value", "unsaved");
  expect(screen.getByText(/Your note is not saved yet/)).toBeTruthy();
  await refusedRead(client);
  expect(screen.getAllByText("Your session ended")).toHaveLength(1);
  await write();
  expect(screen.getByText(/Your last change was not saved/)).toBeTruthy();
  await act(async () => changeTab("logout"));
  expect(screen.getByText("Login page")).toBeTruthy();
  expect(screen.queryByText("Your session ended")).toBeNull();
});

it("keeps a typed note when the sign-in link of a failed Favorites refresh is used", async () => {
  api.fetchMe.mockResolvedValue({ user });
  let signedIn = true;
  const favorite = {
    id: "f", project_id: "p1", project_ids: [], item_type: "section", item_uuid: "s1", note: null,
    context: null, created_at: null, updated_at: null, agreement_uuid: null, tags: [],
  };
  vi.stubGlobal("fetch", vi.fn(async () => signedIn
    ? Response.json({ favorites: [favorite], projects: [], tags: [], sections: {}, agreements: {} })
    : Response.json({ error: "unauthorized", message: "Sign in." }, { status: 401 })));
  vi.stubGlobal("scrollTo", vi.fn());
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  onTestFinished(() => onlineManager.setOnline(true));
  history.replaceState(null, "", "/favorites");
  render(
    <QueryClientProvider client={new QueryClient()}>
      <AuthProvider>
        <FavoritesProvider>
          <Toaster />
          <BrowserRouter>
            <Routes>
              <Route element={<AppLayout />}>
                <Route path="/favorites" element={<ProtectedRoute><Favorites /></ProtectedRoute>} />
                <Route path="/login" element={<p>Login page</p>} />
              </Route>
            </Routes>
          </BrowserRouter>
        </FavoritesProvider>
      </AuthProvider>
    </QueryClientProvider>,
  );
  fireEvent.click(await screen.findByRole("button", { name: /^Add a note for/ }));
  const note = screen.getByRole("textbox", { name: /^Note for/ });
  fireEvent.change(note, { target: { value: "unsaved" } });

  signedIn = false;
  api.fetchMe.mockRejectedValue(new ApiError({ status: 401, message: "Expired" }));
  await act(async () => { onlineManager.setOnline(false); onlineManager.setOnline(true); });
  expect(await screen.findByText("Your session ended")).toBeTruthy();
  const main = within(screen.getByRole("main"));
  const signIn = await main.findByRole("link", { name: "Sign in (opens in a new tab)" });
  expect(signIn.getAttribute("target")).toBe("_blank");
  await act(async () => { fireEvent.click(signIn); });
  expect(window.location.pathname).toBe("/favorites");
  expect(screen.getByRole("textbox", { name: /^Note for/ })).toBe(note);
  expect(note).toHaveProperty("value", "unsaved");

  // The new tab signs in.
  signedIn = true;
  let answer!: () => void;
  api.fetchMe.mockImplementationOnce(() => new Promise((resolve) => { answer = () => resolve({ user }); }));
  await act(async () => changeTab());
  await act(async () => answer());
  await waitFor(() => expect(main.queryByRole("alert")).toBeNull());
  expect(screen.getByRole("textbox", { name: /^Note for/ })).toHaveProperty("value", "unsaved");
});

it.each(["/", "/favorites"])("opens the sign-in form from a page kept after its session ended (%s)", async (start) => {
  api.fetchMe.mockResolvedValueOnce({ user });
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({ error: "unauthorized", message: "Sign in." }, { status: 401 })));
  vi.stubGlobal("scrollTo", vi.fn());
  history.replaceState(null, "", start);
  const page = <><input aria-label="Note" /><Link to="/login?next=%2F">Sign in</Link></>;
  render(
    <QueryClientProvider client={new QueryClient()}>
      <AuthProvider>
        <Toaster />
        <BrowserRouter>
          <Routes>
            <Route element={<AppLayout />}>
              <Route path="/" element={page} />
              <Route path="/favorites" element={<ProtectedRoute>{page}</ProtectedRoute>} />
              <Route path="/login" element={<AccountAccess signup={false} />} />
            </Route>
          </Routes>
        </BrowserRouter>
      </AuthProvider>
    </QueryClientProvider>,
  );
  await act(async () => {});
  api.fetchMe.mockRejectedValue(new ApiError({ status: 401, message: "Expired" }));
  await act(async () => { await expect(patchFavorite("f", { note: "x" })).rejects.toThrow(); });
  expect(screen.getByText("Your session ended")).toBeTruthy();
  await act(async () => { fireEvent.click(within(screen.getByRole("main")).getByRole("link", { name: "Sign in" })); });
  expect(window.location.pathname + window.location.search).toBe("/login?next=%2F");
  expect(await screen.findByLabelText(/password/i)).toBeTruthy();
  expect(screen.queryByText("Your session ended")).toBeNull();
});

it("clears a kept page when another tab signs out", async () => {
  const { write } = await pageWithRefusedWrite();
  api.fetchMe.mockRejectedValue(new ApiError({ status: 401, message: "Expired" }));
  await write();
  await act(async () => changeTab("logout"));
  expect(screen.getByText("Login page")).toBeTruthy();
  expect(screen.queryByText("Your session ended")).toBeNull();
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
    act(() => { result.current.auth.logout("session-ended"); });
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

it.each([
  { next: "u1", committed: "" },
  { next: "u2", committed: "", offline: true },
  { next: "u2", committed: "" },
  { next: "anonymous", committed: "" },
  { next: "u2", committed: "merger" },
])("keeps an unsent keyword only for its owner after switching to $next with query '$committed' ($#)", async ({ next, committed, offline }) => {
  if (offline) api.fetchMe.mockRejectedValueOnce(new TypeError("offline"));
  else api.fetchMe.mockResolvedValueOnce({ user });
  if (next !== "anonymous") {
    api.fetchMe.mockRejectedValueOnce(new TypeError("offline")).mockResolvedValueOnce({ user: { ...user, id: next } });
  }
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({
    results: [], access: { tier: "user" }, page: 1, page_size: 25, total_count: 0, total_pages: 0,
  })));
  vi.stubGlobal("scrollTo", vi.fn());
  function Identity() {
    const auth = useAuth();
    return <output>{auth.user?.id ?? auth.status}</output>;
  }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <AuthProvider>
        <FavoritesProvider>
          <MemoryRouter initialEntries={[committed ? `/search?q=${committed}` : "/search"]}>
            <Identity />
            <Search />
          </MemoryRouter>
        </FavoritesProvider>
      </AuthProvider>
    </QueryClientProvider>,
  );
  await screen.findByText(offline ? "unavailable" : "u1");
  fireEvent.change(screen.getByRole("searchbox"), { target: { value: "private acquisition" } });
  await act(async () => changeTab(next === "anonymous" ? "logout" : "login"));
  if (next !== "anonymous") {
    if (offline) await screen.findByText("unavailable");
    else await screen.findByRole("button", { name: "Try again" });
    await act(async () => { window.dispatchEvent(new Event("online")); });
  }
  await screen.findByText(next);
  expect(loadRecentSearches(next === "anonymous" ? null : next)).toEqual([]);
  expect(screen.getByRole<HTMLInputElement>("searchbox").value).toBe(next === "u1" ? "private acquisition" : committed);
});

it.each(["u1", "u2"])("restores a dormant keyword after Tax only for its owner (%s)", async (next) => {
  api.fetchMe.mockResolvedValueOnce({ user }).mockResolvedValueOnce({ user: { ...user, id: next } });
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({
    results: [], access: { tier: "user" }, page: 1, page_size: 25, total_count: 0, total_pages: 0,
  })));
  const { result } = renderHook(() => ({ auth: useAuth(), search: useSearchState({}, false) }), {
    wrapper: ({ children }) => (
      <QueryClientProvider client={new QueryClient()}>
        <AuthProvider><MemoryRouter>{children}</MemoryRouter></AuthProvider>
      </QueryClientProvider>
    ),
  });
  await waitFor(() => expect(result.current.auth.user?.id).toBe(user.id));
  act(() => result.current.search.onKeywordSubmit("private", "all_terms"));
  act(() => result.current.search.onModeChange("tax"));
  await act(async () => changeTab());
  expect(result.current.auth.user?.id).toBe(next);
  act(() => result.current.search.onModeChange("sections"));
  expect(result.current.search.filters.text_query).toBe(next === "u1" ? "private" : undefined);
  expect(result.current.search.filters.text_match_mode).toBe(next === "u1" ? "all_terms" : undefined);
});

it.each(["u2", "u1", "anonymous"])("keeps reader Find only for its owner after switching to %s", async (next) => {
  api.fetchMe.mockResolvedValueOnce({ user });
  if (next !== "anonymous") api.fetchMe.mockResolvedValueOnce({ user: { ...user, id: next } });
  vi.stubGlobal("scrollTo", vi.fn());
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    if (String(url).endsWith("/reader-index")) return new Response(null, { status: 404 });
    if (String(url).split("?")[0].endsWith("/agreements/A")) {
      return Response.json({
        xml: '<document><body><article uuid="a" title="Article I"><section uuid="s" title="Section 1"><text>Hello world.</text></section></article></body></document>',
        target: "Acme Corp", acquirer: "Buyer Inc", is_redacted: false, year: 2020,
      });
    }
    return Response.json({ results: [], favorites: [], projects: [], tags: [] });
  }));
  function Identity() {
    const auth = useAuth();
    return <output>{auth.user?.id ?? auth.status}</output>;
  }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <AuthProvider>
        <FavoritesProvider>
          <MemoryRouter initialEntries={["/agreements/A"]}>
            <Identity />
            <AgreementReader agreementUuid="A" />
          </MemoryRouter>
        </FavoritesProvider>
      </AuthProvider>
    </QueryClientProvider>,
  );
  await screen.findByText("u1");
  await screen.findByText("Hello world.");
  const find = { name: "Find in agreement" };
  fireEvent.keyDown(window, { key: "f", ctrlKey: true });
  fireEvent.change(await screen.findByRole("searchbox", find), { target: { value: "unsent personal query" } });
  await act(async () => changeTab(next === "anonymous" ? "logout" : "login"));
  await screen.findByText(next);
  await screen.findByText("Hello world.");
  expect(vi.mocked(fetch).mock.calls.map(([url]) => String(url))).toContainEqual(
    expect.stringMatching(/\/agreements\/A\?include_sources=true$/),
  );
  if (!screen.queryByRole("searchbox", find)) fireEvent.keyDown(window, { key: "f", ctrlKey: true });
  expect((await screen.findByRole<HTMLInputElement>("searchbox", find)).value)
    .toBe(next === "u1" ? "unsent personal query" : "");
});

it.each([
  { back: "History", next: "u2", viaTax: false },
  { back: "Back to Search", next: "u2", viaTax: false },
  { back: "History", next: null, viaTax: false },
  { back: "Back to Search", next: null, viaTax: false },
  { back: "History", next: null, viaTax: true },
  { back: "Back to Search", next: "u2", viaTax: true },
])("keeps prior keywords out of history for $next via $back (Tax $viaTax)", async ({ back, next, viaTax }) => {
  api.fetchMe.mockResolvedValueOnce({ user });
  if (next) api.fetchMe.mockResolvedValueOnce({ user: { ...user, id: next } });
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({
    results: [], access: { tier: "user" }, page: 1, page_size: 25, total_count: 0, total_pages: 0,
  })));
  function Results() {
    const { onKeywordSubmit, filters, onModeChange, mode } = useSearchState({}, false);
    const location = useLocation();
    return (
      <>
        <button onClick={() => onKeywordSubmit("acquisition", "phrase")}>Submit</button>
        <button onClick={() => onModeChange(mode === "tax" ? "sections" : "tax")}>
          {mode === "tax" ? "Sections" : "Tax"}
        </button>
        <Link to={buildAgreementHref({ agreementUuid: "A", from: location })}>{filters.text_query ?? "Reader"}</Link>
      </>
    );
  }
  function Reader() {
    const navigate = useNavigate();
    const from = new URLSearchParams(useLocation().search).get("from");
    return (
      <>
        <button onClick={() => navigate(-1)}>History</button>
        <ReaderBackLink origin={parseAgreementOrigin(from)} compact={false} />
      </>
    );
  }
  function Identity() {
    const auth = useAuth();
    return <output>{auth.user?.id ?? auth.status}</output>;
  }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <AuthProvider>
        <MemoryRouter initialEntries={[viaTax ? "/search?year=2024" : "/search"]}>
          <Identity />
          <Routes>
            <Route path="/search" element={<Results />} />
            <Route path="/agreements/:id" element={<Reader />} />
          </Routes>
        </MemoryRouter>
      </AuthProvider>
    </QueryClientProvider>,
  );
  await screen.findByText("u1");
  fireEvent.click(screen.getByText("Submit"));
  await waitFor(() => expect(screen.getByText("acquisition").getAttribute("href")).toContain("q%3Dacquisition"));
  expect(loadRecentSearches("u1")[0].search).toContain("q=acquisition");
  if (viaTax) {
    fireEvent.click(screen.getByText("Tax"));
    await waitFor(() => expect(screen.getByText("acquisition").getAttribute("href")).toContain("mode%3Dtax"));
  }
  fireEvent.click(screen.getByText("acquisition"));
  await screen.findByText("History");
  const prior = loadRecentSearches("u1");
  await act(async () => changeTab(next ? "login" : "logout"));
  await screen.findByText(next ?? "anonymous");
  expect(loadRecentSearches(next)).toEqual([]);
  fireEvent.click(screen.getByText(back));
  if (viaTax) {
    fireEvent.click(await screen.findByText("Sections"));
    await waitFor(() => expect(loadRecentSearches(next)).toHaveLength(1));
    expect(loadRecentSearches(next)[0].search).toBe("year=2024");
    expect(screen.getByText("Reader").getAttribute("href")).not.toContain("acquisition");
  } else {
    await screen.findByText("acquisition");
    expect(loadRecentSearches(next)).toEqual([]);
  }
  expect(loadRecentSearches("u1")).toEqual(prior);
});
