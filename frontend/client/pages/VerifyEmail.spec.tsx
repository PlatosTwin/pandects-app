// @vitest-environment jsdom
import { createElement } from "react";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => ({
  refresh: vi.fn(async () => undefined),
  completeEmailVerification: vi.fn(),
  finalizeZitadelWebsiteAuth: vi.fn(),
}));

vi.mock("@/hooks/use-auth", () => ({
  useAuth: () => ({ status: "anonymous", refresh: mocks.refresh }),
}));
vi.mock("@/lib/auth-api", () => ({
  completeEmailVerification: mocks.completeEmailVerification,
  finalizeZitadelWebsiteAuth: mocks.finalizeZitadelWebsiteAuth,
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

  it("shows the server's message when the exchange fails", async () => {
    mocks.completeEmailVerification.mockRejectedValue(new Error("Code expired."));
    await renderAt("/verify-email?user_id=u1&code=123");
    expect(screen.getByText("Could not verify email")).toBeTruthy();
    expect(screen.getByText("Code expired.")).toBeTruthy();
  });

  it("shows an error, not the waiting message, for an error without a message", async () => {
    mocks.completeEmailVerification.mockRejectedValue(new Error(""));
    await renderAt("/verify-email?user_id=u1&code=123");
    expect(screen.getByText("Could not verify email")).toBeTruthy();
    expect(screen.getByText("Error")).toBeTruthy();
    expect(screen.queryByText("Verifying your email")).toBeNull();
  });
});
