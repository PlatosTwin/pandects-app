// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { ApiError } from "@/lib/api/client";

const mocks = vi.hoisted(() => ({
  status: "authenticated",
  retrySession: vi.fn(async () => undefined),
  confirmPasswordReset: vi.fn(),
}));

vi.mock("@/hooks/use-auth", () => ({
  useAuth: () => ({ status: mocks.status, retrySession: mocks.retrySession }),
}));
vi.mock("@/lib/auth-api", () => ({ confirmPasswordReset: mocks.confirmPasswordReset }));

import ResetPasswordConfirm from "./ResetPasswordConfirm";

const request = { user_id: "u1", code: "abc", password: "a-new-password-1" };

function submitNewPassword() {
  render(
    <MemoryRouter initialEntries={["/reset-password/confirm?user_id=u1&code=abc"]}>
      <ResetPasswordConfirm />
    </MemoryRouter>,
  );
  for (const label of ["New password", "Confirm password"]) {
    fireEvent.change(screen.getByLabelText(label), { target: { value: request.password } });
  }
  fireEvent.click(screen.getByRole("button", { name: "Update password" }));
}

afterEach(() => {
  cleanup();
  window.sessionStorage.clear();
  mocks.retrySession.mockClear();
  mocks.confirmPasswordReset.mockReset();
});

it("says what a reset ended and links to the API keys", async () => {
  mocks.confirmPasswordReset.mockResolvedValue({ status: "updated" });
  submitNewPassword();
  const title = await screen.findByRole("heading", { name: "Password updated" });
  expect(title.contains(document.activeElement)).toBe(true);
  // The focus reads the title, so the alert reads only the rest.
  expect(title.closest("[role=alert]")).toBeNull();
  expect(screen.getByRole("alert").textContent).toMatch(/^Every browser/);
  expect(mocks.confirmPasswordReset).toHaveBeenCalledExactlyOnceWith(request);
  expect(screen.getByText(/Every browser that used this account is signed out/)).toBeTruthy();
  expect(screen.getByText(/MCP apps are disconnected/)).toBeTruthy();
  expect(screen.getByText(/API keys still work/)).toBeTruthy();
  expect(screen.getByRole("link", { name: "account page" }).getAttribute("href")).toBe("/account");
  // This browser's own session ended too.
  expect(mocks.retrySession).toHaveBeenCalledOnce();
});

it("repeats only the sign-out when the password already changed", async () => {
  const message = "Your password was changed, but we could not finish securing your account. Try again.";
  mocks.confirmPasswordReset
    .mockRejectedValueOnce(
      new ApiError({ message, status: 503, code: "sign_out_incomplete", serverMessage: message }),
    )
    .mockResolvedValueOnce({ status: "updated" });
  submitNewPassword();
  expect(await screen.findByText(message)).toBeTruthy();
  expect(screen.getByText("Could not finish the reset")).toBeTruthy();
  expect(screen.queryByLabelText("New password")).toBeNull();
  const retry = screen.getByRole("button", { name: "Try again" });
  expect(document.activeElement).toBe(retry);
  fireEvent.click(retry);
  expect(document.activeElement).toBe(retry);
  expect(await screen.findByRole("heading", { name: "Password updated" })).toBeTruthy();
  expect(mocks.confirmPasswordReset).toHaveBeenLastCalledWith({ ...request, sign_out_only: true });
});

it("keeps the form when the reset itself fails", async () => {
  mocks.confirmPasswordReset.mockRejectedValue(new Error("Code is invalid"));
  submitNewPassword();
  expect(await screen.findByText("Could not reset password")).toBeTruthy();
  expect(screen.getByText("Code is invalid")).toBeTruthy();
  expect(screen.getByLabelText("New password")).toBeTruthy();
  expect(mocks.retrySession).not.toHaveBeenCalled();
});

it("leads from an incomplete link to a new request", () => {
  render(
    <MemoryRouter initialEntries={["/reset-password/confirm"]}>
      <ResetPasswordConfirm />
    </MemoryRouter>,
  );
  expect(screen.getByRole("link", { name: "Request a new password reset email" }).getAttribute("href"))
    .toBe("/reset-password?next=%2Faccount");
});

it("names the length limit and never cuts a long password short", () => {
  submitNewPassword();
  const field = screen.getByLabelText<HTMLInputElement>("New password");
  const help = document.getElementById(field.getAttribute("aria-describedby") ?? "");
  expect(help?.textContent).toBe("Use 8 to 72 characters.");
  // A field with a limit drops the end of a pasted password without a word.
  expect(field.maxLength).toBe(-1);
});
