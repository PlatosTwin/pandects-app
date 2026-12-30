// @vitest-environment jsdom
import { StrictMode } from "react";
import { cleanup, render, screen } from "@testing-library/react";
import { BrowserRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import ResetPasswordConfirm from "@/pages/ResetPasswordConfirm";
import VerifyEmail from "@/pages/VerifyEmail";

const api = vi.hoisted(() => ({
  completeEmailVerification: vi.fn(async (_body: object) => ({ status: "password_required" })),
}));
vi.mock("@/lib/auth-api", () => api);
vi.mock("@/hooks/use-auth", () => ({ useAuth: () => ({ status: "anonymous", refresh: vi.fn() }) }));

afterEach(() => {
  cleanup();
  window.history.replaceState(null, "", "/");
  api.completeEmailVerification.mockClear();
});

it.each([
  ["/verify-email", VerifyEmail],
  ["/reset-password/confirm", ResetPasswordConfirm],
])("takes the code of an emailed link out of the address of %s, and survives a reload", async (path, Page) => {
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
    cleanup();
  }
});
