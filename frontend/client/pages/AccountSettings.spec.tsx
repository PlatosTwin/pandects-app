// @vitest-environment jsdom
import { lazy, Suspense, useState } from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { ProtectedRoute } from "@/components/auth/ProtectedRoute";
import { AuthContext } from "@/contexts/AuthContext";
import AccountSettings from "./AccountSettings";

const deleteAccount = vi.hoisted(() => vi.fn(async () => ({ status: "deleted" })));
vi.mock("@/lib/auth-api", () => ({ deleteAccount }));

afterEach(() => {
  cleanup();
  window.history.replaceState(null, "", "/");
});

it("links to the password reset from the sign-out text", () => {
  render(
    <AuthContext.Provider value={{
      status: "authenticated", user: { id: "u1", email: "a@example.com" }, session_token: null, wakePending: false,
      refresh: async () => undefined, retrySession: async () => undefined, logout: vi.fn(),
    }}>
      <BrowserRouter><AccountSettings /></BrowserRouter>
    </AuthContext.Provider>,
  );
  expect(screen.getByRole("link", { name: "reset it" }).getAttribute("href")).toBe("/reset-password");
});

it("ends a deleted account's session on the home page, not on the login page", async () => {
  const logout = vi.fn();
  const Home = lazy(async () => ({ default: () => <p>Home page</p> }));
  function App() {
    const [user, setUser] = useState<{ id: string; email: string } | null>({ id: "u1", email: "a@example.com" });
    return (
      <AuthContext.Provider value={{
        status: user ? "authenticated" : "anonymous", user, session_token: null, wakePending: false,
        refresh: async () => undefined, retrySession: async () => undefined,
        logout: (reason) => { logout(reason); setUser(null); },
      }}>
        <p>{user ? "Signed in" : "Signed out"}</p>
        <Suspense fallback="Loading">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/account/settings" element={<ProtectedRoute><AccountSettings /></ProtectedRoute>} />
            <Route path="/login" element={<p>Login page</p>} />
          </Routes>
        </Suspense>
      </AuthContext.Provider>
    );
  }
  window.history.replaceState(null, "", "/account/settings");
  render(<BrowserRouter><App /></BrowserRouter>);
  fireEvent.click(screen.getByRole("button", { name: "Delete account" }));
  fireEvent.change(screen.getByLabelText("Confirmation"), { target: { value: "Delete" } });
  fireEvent.click(screen.getByRole("button", { name: "Delete account" }));

  expect(await screen.findByText("Home page")).toBeTruthy();
  expect(await screen.findByText("Signed out")).toBeTruthy();
  expect(screen.queryByText("Login page")).toBeNull();
  expect(window.location.pathname).toBe("/");
  expect(logout).toHaveBeenCalledExactlyOnceWith("session-ended");
});
