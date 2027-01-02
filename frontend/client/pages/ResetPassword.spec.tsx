// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { AuthContext } from "@/contexts/AuthContext";
import ResetPassword from "./ResetPassword";

const api = vi.hoisted(() => ({
  fetchCaptchaSiteKey: vi.fn(async () => ({ enabled: true, site_key: "key" })),
  requestPasswordReset: vi.fn(async () => ({ status: "requested" })),
}));
vi.mock("@/lib/auth-api", () => api);

const user = { id: "u1", email: "member@example.com" };

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

function page(signedIn: boolean, client: QueryClient) {
  return (
    <QueryClientProvider client={client}>
      <AuthContext.Provider value={{
        status: signedIn ? "authenticated" : "loading", user: signedIn ? user : null, session_token: null,
        wakePending: false, refresh: async () => undefined, retrySession: async () => undefined, logout: vi.fn(),
      }}>
        <MemoryRouter initialEntries={["/reset-password"]}>
          <Routes>
            <Route path="/reset-password" element={<ResetPassword />} />
            <Route path="/account" element={<p>Account overview</p>} />
          </Routes>
        </MemoryRouter>
      </AuthContext.Provider>
    </QueryClientProvider>
  );
}

it.each(["at once", "after the first render"])("lets a signed-in person ask for a reset when the session is known %s", async (when) => {
  vi.stubGlobal("turnstile", {
    render: (_: unknown, { callback }: { callback: (token: string) => void }) => { callback("token"); return "widget"; },
    remove: vi.fn(),
    reset: vi.fn(),
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const view = render(page(when === "at once", client));
  if (when !== "at once") view.rerender(page(true, client));

  expect(screen.getByLabelText<HTMLInputElement>("Email").value).toBe(user.email);
  expect(screen.queryByText(/Remembered it/)).toBeNull();
  const send = screen.getByRole<HTMLButtonElement>("button", { name: "Send reset link" });
  await waitFor(() => expect(send.disabled).toBe(false));
  fireEvent.click(send);
  expect(await screen.findByText("Check your email")).toBeTruthy();
  expect(api.requestPasswordReset).toHaveBeenLastCalledWith({ email: user.email, captcha_token: "token" });
  expect(screen.queryByText("Account overview")).toBeNull();
});
