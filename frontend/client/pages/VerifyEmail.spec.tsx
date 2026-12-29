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
