// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeAll, beforeEach, describe, expect, it, onTestFinished, vi } from "vitest";

type AuthState = {
  status: "loading" | "anonymous" | "authenticated";
  user: { id: string; email: string } | null;
  logout: () => void;
  wakePending: boolean;
};

const mocks = vi.hoisted(() => ({
  auth: null as unknown as AuthState,
  toast: vi.fn(),
  trackEvent: vi.fn(),
  logout: vi.fn(),
}));

vi.mock("@/hooks/use-auth", () => ({ useAuth: () => mocks.auth }));
vi.mock("@/hooks/use-toast", () => ({ toast: mocks.toast }));
vi.mock("@/lib/analytics", async (orig) => ({
  ...(await orig<object>()),
  trackEvent: mocks.trackEvent,
}));

import Account from "./Account";
import AccountSettings from "./AccountSettings";

const KEYS = {
  keys: [
    {
      id: "k1",
      name: "laptop",
      prefix: "pdx_aaaa",
      created_at: "2026-11-01T10:00:00Z",
      last_used_at: null,
      revoked_at: null,
    },
    {
      id: "k2",
      name: "old CI",
      prefix: "pdx_cccc",
      created_at: "2026-01-01T10:00:00Z",
      last_used_at: null,
      revoked_at: "2026-03-01T10:00:00Z",
    },
  ],
};
const USAGE = { total: 1234, by_day: [{ day: "2026-12-13", count: 1234 }] };

let calls: string[];
let failKeys: boolean;
let failCreate: boolean;
let failUsage: boolean;
let failDelete: boolean;
let failSignOut: boolean;
let keysBody: typeof KEYS;
let queryClient: QueryClient;

const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
  const url = String(input).replace(/^https?:\/\/[^/]+/, "");
  const method = (init?.method ?? "GET").toUpperCase();
  if (!url.endsWith("/csrf") && !url.endsWith("/health")) {
    calls.push(`${method} ${url}${typeof init?.body === "string" ? ` ${init.body}` : ""}`);
  }
  let status = 200;
  let body: unknown = { status: "ok" };
  if (url.endsWith("/v1/auth/api-keys") && method === "GET") {
    if (failKeys) status = 500;
    body = failKeys ? { error: "keys_down", message: "Key list unavailable" } : keysBody;
  } else if (url.endsWith("/v1/auth/api-keys") && method === "POST") {
    if (failCreate) status = 500;
    body = failCreate
      ? { error: "create failed" }
      : { api_key: KEYS.keys[0], api_key_plaintext: "pdx_new_plaintext" };
  } else if (url.startsWith("/v1/auth/usage")) {
    if (failUsage) status = 500;
    body = failUsage ? { error: "usage_down", message: "Usage is down" } : USAGE;
  }
  if (url.endsWith("/v1/auth/account/delete") && failDelete) {
    status = 503;
    body = { error: "unavailable", message: "Account deletion is down" };
  }
  if (url.endsWith("/v1/auth/logout/everywhere") && failSignOut) {
    status = 503;
    body = { error: "unavailable", message: "Sign-out is down" };
  }
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
});

const signedIn = (): AuthState => ({
  status: "authenticated",
  user: { id: "u1", email: "person@example.com" },
  logout: mocks.logout,
  wakePending: false,
});

function accountTree() {
  return createElement(
    QueryClientProvider,
    { client: queryClient },
    createElement(
      MemoryRouter,
      { initialEntries: ["/account"] },
      createElement(
        Routes,
        null,
        createElement(Route, { path: "/account", element: createElement(Account) }),
        createElement(Route, { path: "/account/settings", element: createElement(AccountSettings) }),
        createElement(Route, { path: "/", element: createElement("p", null, "home page") }),
      ),
    ),
  );
}

async function renderAccount(auth: AuthState) {
  mocks.auth = auth;
  const view = render(accountTree());
  if (auth.status === "authenticated") {
    await screen.findByText(failUsage ? "Usage unavailable" : /Total in selected 1 month period:/);
  }
  return view;
}

async function flush() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 20));
  });
}

beforeAll(() => {
  globalThis.ResizeObserver ??= class {
    observe() {}
    unobserve() {}
    disconnect() {}
  } as unknown as typeof ResizeObserver;
});

beforeEach(() => {
  calls = [];
  failKeys = false;
  failCreate = false;
  failUsage = false;
  failDelete = false;
  failSignOut = false;
  keysBody = KEYS;
  queryClient = new QueryClient();
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  cleanup();
  queryClient.clear();
  vi.unstubAllGlobals();
  mocks.toast.mockReset();
  mocks.trackEvent.mockReset();
  mocks.logout.mockReset();
});

describe("Account page", () => {
  it("shows the sign-in prompt and loads no account data when signed out", async () => {
    await renderAccount({ status: "anonymous", user: null, logout: mocks.logout, wakePending: false });
    expect(
      screen.getByText("Sign in to unlock full access, manage API keys, and view API usage."),
    ).toBeTruthy();
    expect(screen.queryByText("Profile")).toBeNull();
    expect(calls).toEqual([]);
  });

  it("keeps API access and usage on the existing account URL", async () => {
    await renderAccount(signedIn());
    expect(calls).toEqual(["GET /v1/auth/api-keys", "GET /v1/auth/usage?period=1m"]);
    expect(screen.getByRole("link", { name: "API & usage" }).getAttribute("aria-current")).toBe("page");
    expect(screen.getByRole("link", { name: "Saved excerpts" }).getAttribute("href")).toBe("/account/excerpts");
    expect(screen.getByRole("link", { name: "Favorites" }).getAttribute("href")).toBe("/favorites");
    for (const heading of ["API keys", "MCP", "Usage"]) {
      expect(screen.getByRole("heading", { level: 2, name: heading })).toBeTruthy();
    }
    expect(screen.queryByRole("button", { name: "Delete account" })).toBeNull();
    expect(screen.getByRole("table", { name: "Active API keys" }).textContent).toContain("laptop");
    expect(screen.getByRole("table", { name: "Revoked API keys" }).textContent).toContain("old CI");
    expect(
      screen.getByText(/Total in selected 1 month period:/).textContent,
    ).toContain("1,234 API requests.");
  });

  it("says that the link to the docs site opens a new tab", async () => {
    await renderAccount(signedIn());

    expect(screen.getByRole("link", { name: /^docs site ?\(opens in a new tab\)$/ }).getAttribute("target")).toBe("_blank");
  });

  it("names an unnamed key the same in the table as in the phone list", async () => {
    keysBody = { keys: [{ ...KEYS.keys[0], name: null as unknown as string }] };
    await renderAccount(signedIn());

    const table = screen.getByRole("table", { name: "Active API keys" });
    expect(within(table).getByRole("cell", { name: "Untitled key" })).toBeTruthy();
    expect(screen.getAllByText("Untitled key")).toHaveLength(2);
  });

  it("reloads usage with the new range when the range changes", async () => {
    await renderAccount(signedIn());
    fireEvent.click(screen.getByRole("radio", { name: "1W" }));
    expect(await screen.findByText(/Total in selected 1 week period:/)).toBeTruthy();
    expect(calls.at(-1)).toBe("GET /v1/auth/usage?period=1w");
  });

  it("shows daily and cumulative requests from the selected usage series without a pointer", async () => {
    await renderAccount(signedIn());
    fireEvent.click(screen.getByRole("radio", { name: "All" }));
    expect(await screen.findByText(/Total in selected all time period:/)).toBeTruthy();
    fireEvent.click(screen.getByText("View daily requests"));
    const table = within(await screen.findByRole("table", { name: /Requests .*all time/i }));
    expect(table.getAllByRole("rowheader")).toHaveLength(1);
    expect(table.getByRole("columnheader", { name: "Cumulative" })).toBeTruthy();
    expect(table.getAllByRole("cell").map(cell => cell.textContent)).toEqual(["1,234", "1,234"]);
  });

  it("waits for the selected range before reporting a total or drawing a chart", async () => {
    await renderAccount(signedIn());
    expect(screen.getByText("1,234")).toBeTruthy();
    let finish!: (response: Response) => void;
    fetchMock.mockImplementationOnce(() => new Promise<Response>((resolve) => { finish = resolve; }));
    fireEvent.click(screen.getByRole("radio", { name: "1W" }));
    expect(await screen.findByText("Loading usage…")).toBeTruthy();
    expect(screen.queryByText(/Total in selected/)).toBeNull();
    expect(screen.queryByRole("group", { name: /Usage chart/ })).toBeNull();
    expect(screen.getByRole("table", { name: "Active API keys" }).textContent).toContain("laptop");
    finish(new Response(JSON.stringify({ total: 0, by_day: [] }), {
      headers: { "Content-Type": "application/json" },
    }));
    expect((await screen.findByText(/Total in selected 1 week period/)).textContent).toContain("0 API requests.");
  });

  it("offers a retry instead of zero requests if the selected key fails to load", async () => {
    await renderAccount(signedIn());
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
    onTestFinished(() => { Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView"); });
    fireEvent.keyDown(screen.getByRole("combobox", { name: "API key" }), { key: "ArrowDown" });
    failUsage = true;
    fireEvent.click(await screen.findByRole("option", { name: /laptop/ }));
    expect(await screen.findByText("Usage unavailable")).toBeTruthy();
    expect(screen.getByText("Showing: laptop (pdx_aaaa)")).toBeTruthy();
    expect(screen.queryByText(/Total in selected/)).toBeNull();
    expect(screen.queryByRole("group", { name: /Usage chart/ })).toBeNull();
    failUsage = false;
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect((await screen.findByText(/Total in selected 1 month period/)).textContent).toContain("1,234 API requests.");
    expect(calls.at(-1)).toBe("GET /v1/auth/usage?period=1m&api_key_id=k1");
    expect(screen.queryByText("Usage unavailable")).toBeNull();
  });

  it("creates a key with the trimmed name, shows it once, and reloads the data", async () => {
    const view = await renderAccount(signedIn());
    fireEvent.click(screen.getByRole("button", { name: "New key" }));
    await flush();
    expect(screen.getByLabelText<HTMLInputElement>("Key name").maxLength).toBe(120);
    fireEvent.change(screen.getByLabelText("Key name"), { target: { value: "  research  " } });
    fireEvent.click(screen.getByRole("button", { name: "Create key" }));
    await waitFor(() => expect(calls.slice(2)).toEqual([
      'POST /v1/auth/api-keys {"name":"research"}',
      "GET /v1/auth/api-keys",
      "GET /v1/auth/usage?period=1m",
    ]));
    expect(mocks.trackEvent).toHaveBeenCalledWith("api_key_new_click", { from_path: "/account" });
    const reveal = screen.getByRole("alertdialog");
    expect(within(reveal).getByText("Your new API key")).toBeTruthy();
    expect(within(reveal).getByText("pdx_new_plaintext")).toBeTruthy();

    mocks.auth = { ...signedIn(), user: { id: "u2", email: "other@example.com" } };
    keysBody = { keys: [] };
    view.rerender(accountTree());
    expect(screen.queryByText("pdx_new_plaintext")).toBeNull();
    expect(screen.queryByText("laptop")).toBeNull();
    await flush();
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(screen.queryByText("old CI")).toBeNull();
  });

  it("lists a new key whose answer was lost", async () => {
    keysBody = { keys: [] };
    await renderAccount(signedIn());
    fireEvent.click(screen.getByRole("button", { name: "New key" }));
    await flush();
    vi.stubGlobal("fetch", async (...request: Parameters<typeof fetchMock>) => {
      const response = await fetchMock(...request);
      if (request[1]?.method !== "POST") return response;
      keysBody = KEYS;
      throw new TypeError("Failed to fetch");
    });
    fireEvent.click(screen.getByRole("button", { name: "Create key" }));
    expect((await screen.findAllByText("laptop")).length).toBeGreaterThan(0);
    expect(mocks.toast).toHaveBeenCalledWith(expect.objectContaining({ title: "Failed to create API key" }));
    expect(screen.getByRole("dialog", { name: "New API key" })).toBeTruthy();
  });

  it("keeps the create dialog open and shows a toast when creation fails", async () => {
    failCreate = true;
    await renderAccount(signedIn());
    fireEvent.click(screen.getByRole("button", { name: "New key" }));
    await flush();
    fireEvent.click(screen.getByRole("button", { name: "Create key" }));
    await flush();
    expect(mocks.toast).toHaveBeenCalledWith(
      expect.objectContaining({ title: "Failed to create API key" }),
    );
    expect(screen.getByRole("dialog", { name: "New API key" })).toBeTruthy();
  });

  it.each([
    { open: "", action: "Refresh", write: "GET /v1/auth/api-keys" },
    { open: "New key", action: "Create key", write: "POST /v1/auth/api-keys" },
    { open: "Revoke laptop (pdx_aaaa)", action: "Revoke key", write: "DELETE /v1/auth/api-keys/k1" },
    { open: "Delete API key permanently: laptop (pdx_aaaa)", action: "Delete key", write: "DELETE /v1/auth/api-keys/k1/permanent" },
  ])("keeps focus on $action while it runs and sends it once", async ({ open, action, write }) => {
    await renderAccount(signedIn());
    if (open) fireEvent.click(screen.getAllByRole("button", { name: open })[0]);
    const button = await screen.findByRole("button", { name: action });
    const before = calls.length;
    vi.stubGlobal("fetch", (...request: Parameters<typeof fetchMock>) => {
      const response = fetchMock(...request);
      return String(request[0]).endsWith("/csrf") ? response : new Promise(() => {});
    });
    button.focus();
    fireEvent.click(button);
    await waitFor(() => expect(button.getAttribute("aria-disabled")).toBe("true"));
    expect(button).toHaveProperty("disabled", false);
    expect(document.activeElement).toBe(button);
    fireEvent.click(button);
    await flush();
    expect(calls.slice(before).filter((call) => call.startsWith(write))).toHaveLength(1);
  });

  it.each([
    ["New key", "Create key"],
    ["Revoke laptop (pdx_aaaa)", "Revoke key"],
    ["Delete API key permanently: old CI (pdx_cccc)", "Delete key"],
  ])("returns focus to %s on cancel, and to New key after the change", async (name, action) => {
    await renderAccount(signedIn());
    const start = () => {
      const opener = screen.getAllByRole("button", { name })[0];
      opener.focus();
      fireEvent.click(opener);
      return opener;
    };
    const opener = start();
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(document.activeElement).toBe(opener));

    start();
    const confirm = await screen.findByRole("button", { name: action });
    // The next read has no row for the changed key.
    if (action !== "Create key") keysBody = { keys: [] };
    confirm.focus();
    fireEvent.click(confirm);
    if (action === "Create key") {
      await screen.findByText("pdx_new_plaintext");
      fireEvent.click(screen.getByRole("button", { name: "Close" }));
    }
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("button", { name: "New key" })));
  });

  it("revokes the chosen key after the confirm step", async () => {
    await renderAccount(signedIn());
    fireEvent.click(within(screen.getByRole("table", { name: "Active API keys" })).getByRole("button", { name: /^Revoke / }));
    await flush();
    const dialog = screen.getByRole("alertdialog");
    expect(dialog.textContent).toContain("This will immediately disable laptop.");
    fireEvent.click(within(dialog).getByRole("button", { name: "Revoke key" }));
    await flush();
    expect(calls.slice(2, 3)).toEqual(["DELETE /v1/auth/api-keys/k1"]);
    expect(mocks.toast).toHaveBeenCalledWith({ title: "API key revoked" });
  });

  it.each([
    ["Active API keys", /^Revoke /, "Revoke key"],
    ["Revoked API keys", /^Delete API key permanently/, "Delete key"],
  ])("keeps a long name and the action reachable in the %s confirmation", async (table, open, action) => {
    const name = "W".repeat(120);
    keysBody = { keys: KEYS.keys.map((key) => ({ ...key, name })) };
    await renderAccount(signedIn());
    fireEvent.click(within(screen.getByRole("table", { name: table })).getByRole("button", { name: open }));
    const dialog = await screen.findByRole("alertdialog");
    expect(within(dialog).getByText(name)).toBeTruthy();
    expect(within(dialog).getByRole("button", { name: action })).toBeTruthy();
    expect([...dialog.classList]).toEqual(expect.arrayContaining([
      "grid-cols-1", "wrap-anywhere", "max-h-[calc(100dvh-2rem)]", "overflow-y-auto",
    ]));
  });

  it("deletes a revoked key permanently after the confirm step", async () => {
    await renderAccount(signedIn());
    const revoked = screen.getByRole("table", { name: "Revoked API keys" });
    fireEvent.click(within(revoked).getByRole("button", { name: "Delete API key permanently: old CI (pdx_cccc)" }));
    await flush();
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Delete key" }));
    await flush();
    expect(calls.slice(2, 3)).toEqual(["DELETE /v1/auth/api-keys/k2/permanent"]);
    expect(mocks.trackEvent).toHaveBeenCalledWith("api_key_permanent_delete_click", {
      from_path: "/account",
      was_revoked: true,
    });
  });

  it("previews browser reading preferences in Settings", async () => {
    await renderAccount(signedIn());
    fireEvent.click(screen.getByRole("link", { name: "Settings" }));
    fireEvent.click(screen.getByRole("radio", { name: "Fade text" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Accent periods" }));
    expect(document.querySelector(".reader-parenthetical-fade")?.textContent).toBe("(including accrued interest)");
    expect(document.querySelector(".reader-period")?.textContent).toBe(".");
    expect(localStorage.getItem("pandects.reader.largePeriods")).toBe("1");
    localStorage.clear();
  });

  it("signs out everywhere, and keeps the session when that fails", async () => {
    await renderAccount(signedIn());
    fireEvent.click(screen.getByRole("link", { name: "Settings" }));
    expect(screen.getByText(/signs out every browser, including this one, and disconnects your MCP apps/)).toBeTruthy();
    expect(screen.getByText(/API keys still work/)).toBeTruthy();
    failSignOut = true;
    fireEvent.click(screen.getByRole("button", { name: "Sign out everywhere" }));
    await flush();
    expect(mocks.toast).toHaveBeenLastCalledWith({
      title: "Could not sign out", description: "Sign-out is down.", variant: "destructive",
    });
    expect(mocks.logout).not.toHaveBeenCalled();

    failSignOut = false;
    fireEvent.click(screen.getByRole("button", { name: "Sign out everywhere" }));
    await flush();
    expect(calls.slice(-1)).toEqual(["POST /v1/auth/logout/everywhere"]);
    expect(mocks.logout).toHaveBeenCalledExactlyOnceWith("session-ended");
  });

  it("deletes the account only after the user types Delete, then signs out and goes home", async () => {
    await renderAccount(signedIn());
    fireEvent.click(screen.getByRole("link", { name: "Settings" }));
    expect(screen.getByText("person@example.com")).toBeTruthy();
    expect(screen.getByRole("heading", { level: 2, name: "Profile" })).toBeTruthy();
    expect(screen.getByText(/revokes your API keys and MCP access/)).toBeTruthy();
    // The privacy policy lists the same kept items under "Account deletion".
    expect(screen.getByText(/keeps your saved items, projects, tags, and notes, and your usage, page-view, session, sign-in, and legal acceptance records, including IP addresses/)).toBeTruthy();
    expect(screen.getByText(/keeps your sign-up source, API key and connected AI app records, and AI app feedback/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Delete account" }));
    await flush();
    const dialog = screen.getByRole("alertdialog");
    const confirm = within(dialog).getByRole("button", { name: "Delete account" });
    fireEvent.change(within(dialog).getByLabelText("Confirmation"), { target: { value: "delete" } });
    expect((confirm as HTMLButtonElement).disabled).toBe(true);
    fireEvent.change(within(dialog).getByLabelText("Confirmation"), { target: { value: "Delete" } });
    expect((confirm as HTMLButtonElement).disabled).toBe(false);
    fireEvent.click(confirm);
    await flush();
    expect(calls.slice(2)).toEqual(['POST /v1/auth/account/delete {"confirm":"Delete"}']);
    expect(mocks.logout).toHaveBeenCalledTimes(1);
    expect(mocks.logout).toHaveBeenCalledWith("session-ended");
    expect(screen.getByText("home page")).toBeTruthy();
  });

  it("keeps the range on its own and resets it for the next user", async () => {
    const view = await renderAccount(signedIn());
    fireEvent.click(screen.getByRole("radio", { name: "1W" }));
    expect(await screen.findByText(/Total in selected 1 week period:/)).toBeTruthy();

    mocks.auth = { ...signedIn(), user: { id: "u2", email: "other@example.com" } };
    view.rerender(accountTree());
    expect(await screen.findByText(/Total in selected 1 month period:/)).toBeTruthy();
    expect(calls.at(-1)).toBe("GET /v1/auth/usage?period=1m");
  });

  it("refetches keys and usage when the tab becomes visible again", async () => {
    await renderAccount(signedIn());
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 1300));
    });
    calls = [];
    await act(async () => {
      // Browsers fire visibilitychange at the document and it bubbles to window.
      document.dispatchEvent(new Event("visibilitychange", { bubbles: true }));
    });
    await flush();
    expect(calls).toEqual(["GET /v1/auth/api-keys", "GET /v1/auth/usage?period=1m"]);
    expect(mocks.toast).not.toHaveBeenCalled();
  });

  it("falls back to all keys when the chosen key is gone after a reload", async () => {
    await renderAccount(signedIn());
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
    onTestFinished(() => { Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView"); });
    fireEvent.keyDown(screen.getByRole("combobox", { name: "API key" }), { key: "ArrowDown" });
    fireEvent.click(await screen.findByRole("option", { name: /laptop/ }));
    await screen.findByText(/Total in selected 1 month period/);
    expect(calls.at(-1)).toBe("GET /v1/auth/usage?period=1m&api_key_id=k1");
    calls = [];
    keysBody = { keys: [KEYS.keys[1]!] };
    fireEvent.click(
      within(screen.getByRole("table", { name: "Active API keys" })).getByRole("button", {
        name: /^Revoke /,
      }),
    );
    await flush();
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Revoke key" }));
    await screen.findByText("Showing: All keys");
    await waitFor(() => expect(calls).toContain("GET /v1/auth/usage?period=1m"));
    expect(calls.filter((c) => c.includes("api_key_id"))).toEqual([]);
  });

  it("only reports an empty key list after a successful response", async () => {
    failKeys = true;
    mocks.auth = signedIn();
    render(accountTree());
    await screen.findByText("Account data unavailable");
    expect(screen.queryAllByText("No active API keys.")).toHaveLength(0);
    expect(screen.queryByText(/Create an API key to use/)).toBeNull();
    expect(screen.queryByText(/Total in selected/)).toBeNull();

    failKeys = false;
    keysBody = { keys: [] };
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    await screen.findByText(/Total in selected/);
    expect(screen.queryByText("Account data unavailable")).toBeNull();
    expect(screen.getAllByText("No active API keys.")).toHaveLength(2);
  });

  it("identifies the last known keys when a refresh fails", async () => {
    await renderAccount(signedIn());
    failKeys = true;
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    await screen.findByText("Couldn’t refresh API keys");
    expect(screen.getByRole("table", { name: "Active API keys" }).textContent).toContain("laptop");
    expect(screen.getByRole("table", { name: "Revoked API keys" }).textContent).toContain("old CI");
  });

  it("does not show a revoked key as active if the next read fails", async () => {
    await renderAccount(signedIn());
    failKeys = true;
    fireEvent.click(within(screen.getByRole("table", { name: "Active API keys" })).getByRole("button", { name: /^Revoke / }));
    const dialog = await screen.findByRole("alertdialog");
    fireEvent.click(within(dialog).getByRole("button", { name: "Revoke key" }));
    await screen.findByText("Account data unavailable");
    expect(screen.queryAllByText("laptop")).toHaveLength(0);
    expect(screen.queryAllByText("No active API keys.")).toHaveLength(0);
    expect(mocks.toast).toHaveBeenCalledWith({ title: "API key revoked" });
  });

  it("gives the server's reason when a refresh or an account deletion fails", async () => {
    await renderAccount(signedIn());
    failKeys = true;
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    await waitFor(() => expect(mocks.toast).toHaveBeenLastCalledWith({
      title: "Failed to refresh", description: "Key list unavailable.",
    }));
    failDelete = true;
    fireEvent.click(screen.getByRole("link", { name: "Settings" }));
    fireEvent.click(screen.getByRole("button", { name: "Delete account" }));
    const dialog = await screen.findByRole("alertdialog");
    fireEvent.change(within(dialog).getByLabelText("Confirmation"), { target: { value: "Delete" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete account" }));
    await waitFor(() => expect(mocks.toast).toHaveBeenLastCalledWith({
      title: "Delete failed", description: "Account deletion is down.",
    }));
  });

  it("shows a failed first usage load in the card and in one toast", async () => {
    failUsage = true;
    await renderAccount(signedIn());
    expect(screen.getByText("Usage unavailable")).toBeTruthy();
    expect(screen.queryByText(/Total in selected/)).toBeNull();
    expect(screen.getByText("Usage is down.")).toBeTruthy();
    expect(mocks.toast).toHaveBeenCalledTimes(1);
    expect(mocks.toast).toHaveBeenCalledWith(
      { title: "Failed to load usage", description: "Usage is down." },
    );
  });
});
