// @vitest-environment jsdom
import { StrictMode } from "react";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { BrowserRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import ResetPasswordConfirm from "@/pages/ResetPasswordConfirm";
import VerifyEmail from "@/pages/VerifyEmail";

const api = vi.hoisted(() => ({
  completeEmailVerification: vi.fn(async (_body: object): Promise<object> => ({ status: "password_required" })),
  confirmPasswordReset: vi.fn(async (_body: object) => ({ status: "updated" })),
}));
vi.mock("@/lib/auth-api", () => api);
vi.mock("@/hooks/use-auth", () => ({ useAuth: () => ({ status: "anonymous", refresh: vi.fn() }) }));

afterEach(() => {
  cleanup();
  window.sessionStorage.clear();
  window.history.replaceState(null, "", "/");
  api.completeEmailVerification.mockClear();
});

it.each([
  ["/verify-email", VerifyEmail],
  ["/reset-password/confirm", ResetPasswordConfirm],
])("takes the code of an emailed link out of the address of %s, and survives the skip link and a reload", async (path, Page) => {
  const open = () => render(<StrictMode><BrowserRouter><Page /></BrowserRouter></StrictMode>);
  window.history.replaceState(null, "", `${path}?user_id=u1&code=secret&org_id=o1&next=%2Fsearch`);

  for (const visit of ["first", "reload"]) {
    open();
    expect((await screen.findByLabelText<HTMLInputElement>("New password")).disabled, visit).toBe(false);
    expect(window.location.pathname + window.location.search).toBe(`${path}?next=%2Fsearch`);
    if (Page === VerifyEmail) {
      expect(api.completeEmailVerification).toHaveBeenLastCalledWith({
        user_id: "u1", code: "secret", next: "/search",
      });
    }
    // "Skip to content" adds a history entry that the router knows nothing about.
    window.location.hash = "main-content";
    expect(JSON.stringify(window.history.state) ?? "").not.toContain("secret");
    cleanup();
    window.history.replaceState(window.history.state, "", window.location.pathname + window.location.search);
  }
});

it("forgets a verification link when its code is used", async () => {
  const open = () => render(<BrowserRouter><VerifyEmail /></BrowserRouter>);
  api.completeEmailVerification.mockResolvedValueOnce({
    status: "legal_required", next_path: "/account", user: { id: "u1", email: "a@example.com" },
  });
  window.history.replaceState(null, "", "/verify-email?user_id=u1&code=secret");
  open();
  await screen.findByRole("checkbox");
  cleanup();
  open();
  expect(await screen.findByText(/This link is incomplete, or it was already used/)).toBeTruthy();
  expect(api.completeEmailVerification).toHaveBeenCalledOnce();
});

it("forgets a reset link when the password changed", async () => {
  const open = () => render(<BrowserRouter><ResetPasswordConfirm /></BrowserRouter>);
  window.history.replaceState(null, "", "/reset-password/confirm?user_id=u1&code=secret");
  open();
  for (const label of ["New password", "Confirm password"]) {
    fireEvent.change(screen.getByLabelText(label), { target: { value: "a-new-password-1" } });
  }
  expect(window.sessionStorage).toHaveLength(1);
  fireEvent.click(screen.getByRole("button", { name: "Update password" }));
  await waitFor(() => expect(window.sessionStorage).toHaveLength(0));
  cleanup();
  open();
  expect(screen.getByText(/The reset link is incomplete, or it was already used/)).toBeTruthy();
});
