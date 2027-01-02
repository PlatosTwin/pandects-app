// @vitest-environment jsdom
import { createElement } from "react";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "@/lib/api/client";

const mocks = vi.hoisted(() => ({
  refresh: vi.fn(async () => undefined),
  completeEmailVerification: vi.fn(),
  finalizeZitadelWebsiteAuth: vi.fn(),
  resendEmailVerification: vi.fn(),
}));

vi.mock("@/hooks/use-auth", () => ({
  useAuth: () => ({ status: "anonymous", refresh: mocks.refresh }),
}));
vi.mock("@/lib/auth-api", () => ({
  completeEmailVerification: mocks.completeEmailVerification,
  finalizeZitadelWebsiteAuth: mocks.finalizeZitadelWebsiteAuth,
  resendEmailVerification: mocks.resendEmailVerification,
}));

import VerifyEmail from "./VerifyEmail";

async function renderAt(url: string) {
  render(
    createElement(
      MemoryRouter,
      { initialEntries: [url] },
      createElement(
        Routes,
        null,
        createElement(Route, { path: "/verify-email", element: createElement(VerifyEmail) }),
        createElement(Route, { path: "/search", element: createElement("p", null, "search page") }),
      ),
    ),
  );
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 10));
  });
}

afterEach(() => {
  cleanup();
  mocks.refresh.mockClear();
  mocks.completeEmailVerification.mockReset();
  mocks.finalizeZitadelWebsiteAuth.mockReset();
  mocks.resendEmailVerification.mockReset();
});

describe("VerifyEmail", () => {
  it("exchanges the code once, refreshes the session and goes to next", async () => {
    mocks.completeEmailVerification.mockResolvedValue({
      status: "authenticated",
      next_path: "/search",
      user: { id: "u1", email: "a@example.com" },
    });
    await renderAt("/verify-email?user_id=u1&code=123&next=%2Fsearch");

    expect(mocks.completeEmailVerification).toHaveBeenCalledTimes(1);
    expect(mocks.completeEmailVerification).toHaveBeenCalledWith({
      user_id: "u1",
      code: "123",
      next: "/search",
    });
    expect(mocks.refresh).toHaveBeenCalledTimes(1);
    expect(screen.getByText("search page")).toBeTruthy();
  });

  it("shows a failed final step beside the terms and lets the user retry without reusing the code", async () => {
    const user = { id: "u1", email: "a@example.com" };
    mocks.completeEmailVerification.mockResolvedValue({ status: "legal_required", user });
    mocks.finalizeZitadelWebsiteAuth
      .mockRejectedValueOnce(new Error("Please try again."))
      .mockResolvedValueOnce({ status: "authenticated", next_path: "/search", user });
    await renderAt("/verify-email?user_id=u1&code=123");
    fireEvent.click(await screen.findByRole("checkbox"));
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));
    expect(await screen.findByText("Please try again.")).toBeTruthy();
    expect(mocks.refresh).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));
    expect(await screen.findByText("search page")).toBeTruthy();
    expect(mocks.completeEmailVerification).toHaveBeenCalledOnce();
  });

  it("asks for a password in another browser and sends it with the same code", async () => {
    mocks.completeEmailVerification
      .mockResolvedValueOnce({ status: "password_required", next_path: "/search" })
      .mockRejectedValueOnce(new Error("Password must contain a number"))
      .mockResolvedValueOnce({
        status: "authenticated",
        next_path: "/search",
        user: { id: "u1", email: "a@example.com" },
      });
    await renderAt("/verify-email?user_id=u1&code=123&next=%2Fsearch");
    expect(screen.getByRole("heading", { name: "Choose a password" })).toBeTruthy();
    expect(mocks.refresh).not.toHaveBeenCalled();
    const submit = screen.getByRole("button", { name: "Set password and continue" });
    const enter = (label: string, value: string) =>
      fireEvent.change(screen.getByLabelText(label), { target: { value } });

    enter("New password", "a-new-password");
    enter("Confirm password", "another-password");
    fireEvent.click(submit);
    expect(screen.getByRole("alert").textContent).toBe("Passwords do not match.");
    expect(document.activeElement).toBe(screen.getByLabelText("Confirm password"));
    expect(mocks.completeEmailVerification).toHaveBeenCalledOnce();

    enter("Confirm password", "a-new-password");
    fireEvent.click(submit);
    expect(await screen.findByText("Password must contain a number")).toBeTruthy();

    enter("New password", "a-new-password-1");
    enter("Confirm password", "a-new-password-1");
    fireEvent.click(submit);
    expect(await screen.findByText("search page")).toBeTruthy();
    expect(mocks.completeEmailVerification).toHaveBeenLastCalledWith({
      user_id: "u1",
      code: "123",
      next: "/search",
      password: "a-new-password-1",
    });
  });

  it("leaves a way out of the password step when the link has expired", async () => {
    mocks.completeEmailVerification
      .mockResolvedValueOnce({ status: "password_required", next_path: "/account" })
      .mockRejectedValueOnce(new Error("Code is expired"));
    mocks.resendEmailVerification
      .mockRejectedValueOnce(new Error("Too many attempts for this email."))
      .mockResolvedValueOnce({
        status: "verification_required",
        user: { email: "a@example.com" },
      });
    await renderAt("/verify-email?user_id=u1&code=123");
    expect(screen.getByRole("link", { name: "Back to sign in" }).getAttribute("href")).toBe("/login");
    for (const label of ["New password", "Confirm password"]) {
      fireEvent.change(screen.getByLabelText(label), { target: { value: "a-new-password-1" } });
    }
    fireEvent.click(screen.getByRole("button", { name: "Set password and continue" }));
    expect(await screen.findByText("Code is expired")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Get a new email" }));
    const email = screen.getByLabelText("Email");
    expect(document.activeElement).toBe(email);
    expect(screen.queryByText("Code is expired")).toBeNull();
    expect(screen.queryByLabelText("New password")).toBeNull();
    expect(screen.getByRole("link", { name: "Back to sign in" })).toBeTruthy();
    fireEvent.change(email, { target: { value: "a@example.com" } });
    fireEvent.click(screen.getByRole("button", { name: "Send email" }));
    expect(await screen.findByText("Could not send the email")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Send email" }));
    const sent = await screen.findByRole("heading", { name: "Check your email" });
    expect(document.activeElement?.contains(sent)).toBe(true);
    expect(document.activeElement).not.toBe(document.body);
    expect(mocks.resendEmailVerification).toHaveBeenLastCalledWith({ email: "a@example.com" });
    expect(screen.queryByText("Could not send the email")).toBeNull();
    expect(screen.getByRole("link", { name: "Back to sign in" })).toBeTruthy();
  });

  it("closes the password form when the link does not work any more", async () => {
    mocks.completeEmailVerification
      .mockResolvedValueOnce({ status: "password_required", next_path: "/account" })
      .mockRejectedValueOnce(
        new ApiError({ status: 400, code: "verification_link_invalid", message: "This link expired, or it was already used or replaced." }),
      );
    await renderAt("/verify-email?user_id=u1&code=123");
    for (const label of ["New password", "Confirm password"]) {
      fireEvent.change(screen.getByLabelText(label), { target: { value: "a-new-password-1" } });
    }
    fireEvent.click(screen.getByRole("button", { name: "Set password and continue" }));
    expect(await screen.findByText("This link expired, or it was already used or replaced.")).toBeTruthy();
    expect(screen.queryByLabelText("New password")).toBeNull();
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Get a new email" }));
    expect(screen.getByRole("link", { name: "Back to sign in" })).toBeTruthy();
  });

  it("shows the server's message when the exchange fails", async () => {
    mocks.completeEmailVerification.mockRejectedValue(new Error("Code expired."));
    await renderAt("/verify-email?user_id=u1&code=123");
    expect(screen.getByText("Could not verify email")).toBeTruthy();
    expect(screen.getByText("Code expired.")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Get a new email" }));
    expect(document.activeElement).toBe(screen.getByLabelText("Email"));
  });

  it("shows an error, not the waiting message, for an error without a message", async () => {
    mocks.completeEmailVerification.mockRejectedValue(new Error(""));
    await renderAt("/verify-email?user_id=u1&code=123");
    expect(screen.getByText("Could not verify email")).toBeTruthy();
    expect(screen.getByText("Error")).toBeTruthy();
    expect(screen.queryByText("Verifying your email")).toBeNull();
  });
});
