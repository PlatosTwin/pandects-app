// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { createElement } from "react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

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
let failCreate: boolean;

const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
  const url = String(input).replace(/^https?:\/\/[^/]+/, "");
  const method = (init?.method ?? "GET").toUpperCase();
  if (!url.endsWith("/csrf") && !url.endsWith("/health")) {
    calls.push(`${method} ${url}${typeof init?.body === "string" ? ` ${init.body}` : ""}`);
  }
  let status = 200;
  let body: unknown = { status: "ok" };
  if (url.endsWith("/v1/auth/api-keys") && method === "GET") body = KEYS;
  else if (url.endsWith("/v1/auth/api-keys") && method === "POST") {
    if (failCreate) status = 500;
    body = failCreate
      ? { error: "create failed" }
      : { api_key: KEYS.keys[0], api_key_plaintext: "pdx_new_plaintext" };
  } else if (url.startsWith("/v1/auth/usage")) body = USAGE;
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

async function renderAccount(auth: AuthState) {
  mocks.auth = auth;
  render(
    createElement(
      MemoryRouter,
      { initialEntries: ["/account"] },
      createElement(
        Routes,
        null,
        createElement(Route, { path: "/account", element: createElement(Account) }),
        createElement(Route, { path: "/", element: createElement("p", null, "home page") }),
      ),
    ),
  );
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 20));
  });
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
  failCreate = false;
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  cleanup();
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

  it("loads keys, then usage for the default range, and renders every card", async () => {
    await renderAccount(signedIn());
    expect(calls).toEqual(["GET /v1/auth/api-keys", "GET /v1/auth/usage?period=1m"]);
    expect(screen.getByText("person@example.com")).toBeTruthy();
    for (const heading of ["Profile", "API keys", "MCP", "Usage"]) {
      expect(screen.getByRole("heading", { level: 2, name: heading })).toBeTruthy();
    }
    expect(screen.getByRole("heading", { level: 2, name: "Delete account" })).toBeTruthy();
    expect(screen.getByRole("table", { name: "Active API keys" }).textContent).toContain("laptop");
    expect(screen.getByRole("table", { name: "Revoked API keys" }).textContent).toContain("old CI");
    expect(
      screen.getByText(/Total in selected 1 month period:/).textContent,
    ).toContain("1,234 API requests.");
  });

  it("reloads usage with the new range when the range changes", async () => {
    await renderAccount(signedIn());
    fireEvent.click(screen.getByRole("radio", { name: "1W" }));
    await flush();
    expect(calls.at(-1)).toBe("GET /v1/auth/usage?period=1w");
    expect(screen.getByText(/Total in selected 1 week period:/)).toBeTruthy();
  });

  it("creates a key with the trimmed name, shows it once, and reloads the data", async () => {
    await renderAccount(signedIn());
    fireEvent.click(screen.getByRole("button", { name: "New key" }));
    await flush();
    fireEvent.change(screen.getByLabelText("Key name"), { target: { value: "  research  " } });
    fireEvent.click(screen.getByRole("button", { name: "Create key" }));
    await flush();
    expect(calls.slice(2)).toEqual([
      'POST /v1/auth/api-keys {"name":"research"}',
      "GET /v1/auth/api-keys",
      "GET /v1/auth/usage?period=1m",
    ]);
    expect(mocks.trackEvent).toHaveBeenCalledWith("api_key_new_click", { from_path: "/account" });
    const reveal = screen.getByRole("alertdialog");
    expect(within(reveal).getByText("Your new API key")).toBeTruthy();
    expect(within(reveal).getByText("pdx_new_plaintext")).toBeTruthy();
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

  it("revokes the chosen key after the confirm step", async () => {
    await renderAccount(signedIn());
    fireEvent.click(within(screen.getByRole("table", { name: "Active API keys" })).getByRole("button", { name: "Revoke" }));
    await flush();
    const dialog = screen.getByRole("alertdialog");
    expect(dialog.textContent).toContain("This will immediately disable laptop.");
    fireEvent.click(within(dialog).getByRole("button", { name: "Revoke key" }));
    await flush();
    expect(calls.slice(2, 3)).toEqual(["DELETE /v1/auth/api-keys/k1"]);
    expect(mocks.toast).toHaveBeenCalledWith({ title: "API key revoked" });
  });

  it("deletes a revoked key permanently after the confirm step", async () => {
    await renderAccount(signedIn());
    const revoked = screen.getByRole("table", { name: "Revoked API keys" });
    fireEvent.click(within(revoked).getByRole("button", { name: "Delete API key permanently" }));
    await flush();
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Delete key" }));
    await flush();
    expect(calls.slice(2, 3)).toEqual(["DELETE /v1/auth/api-keys/k2/permanent"]);
    expect(mocks.trackEvent).toHaveBeenCalledWith("api_key_permanent_delete_click", {
      from_path: "/account",
      was_revoked: true,
    });
  });

  it("deletes the account only after the user types Delete, then signs out and goes home", async () => {
    await renderAccount(signedIn());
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
    expect(screen.getByText("home page")).toBeTruthy();
  });
});
