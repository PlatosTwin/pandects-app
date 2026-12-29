// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";
import { rememberVerificationReturn, takeVerificationReturn } from "./verification-return";

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
  localStorage.clear();
});

it("only restores the matching account's destination once, including MCP authorization", () => {
  const next = "/v1/auth/oauth/authorize?client_id=example&state=pending&code_challenge=test";
  rememberVerificationReturn("a", next);
  expect(takeVerificationReturn("b")).toBeNull();
  expect(takeVerificationReturn("a")).toBe(next);
  expect(takeVerificationReturn("a")).toBeNull();
});

it("expires a pending return after fifteen minutes", () => {
  vi.useFakeTimers();
  rememberVerificationReturn("a", "/favorites");
  vi.advanceTimersByTime(15 * 60 * 1000);
  expect(takeVerificationReturn("a")).toBeNull();
  expect(localStorage.length).toBe(0);
});

it.each(["//example.org", "https://example.org", "/verify-email?code=123", "/reset-password/confirm?token=abc"])(
  "does not save a sensitive or external destination %s",
  (path) => {
    rememberVerificationReturn("a", path);
    expect(localStorage.length).toBe(0);
  },
);

it("falls back to normal verification when browser storage is blocked", () => {
  vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => { throw new Error("blocked"); });
  vi.spyOn(Storage.prototype, "removeItem").mockImplementation(() => { throw new Error("blocked"); });
  rememberVerificationReturn("a", "/favorites");
  expect(takeVerificationReturn("a")).toBeNull();
});
