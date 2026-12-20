// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  readLocalStorage,
  readSessionStorage,
  removeLocalStorage,
  removeSessionStorage,
  writeLocalStorage,
  writeSessionStorage,
} from "./storage";

afterEach(() => {
  vi.restoreAllMocks();
  window.localStorage.clear();
  window.sessionStorage.clear();
});

describe("local storage helpers", () => {
  it("read, write and remove a key", () => {
    expect(readLocalStorage("k")).toBeNull();
    writeLocalStorage("k", "v");
    expect(window.localStorage.getItem("k")).toBe("v");
    expect(readLocalStorage("k")).toBe("v");
    removeLocalStorage("k");
    expect(readLocalStorage("k")).toBeNull();
  });

  it("do not throw when storage refuses access", () => {
    const refuse = () => {
      throw new DOMException("denied", "SecurityError");
    };
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(refuse);
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(refuse);
    vi.spyOn(Storage.prototype, "removeItem").mockImplementation(refuse);
    expect(readLocalStorage("k")).toBeNull();
    expect(() => writeLocalStorage("k", "v")).not.toThrow();
    expect(() => removeLocalStorage("k")).not.toThrow();
  });

  it("keep session storage apart from local storage", () => {
    writeSessionStorage("k", "s");
    expect(window.sessionStorage.getItem("k")).toBe("s");
    expect(readLocalStorage("k")).toBeNull();
    expect(readSessionStorage("k")).toBe("s");
    removeSessionStorage("k");
    expect(readSessionStorage("k")).toBeNull();
  });

  it("do not throw when session storage refuses access", () => {
    const refuse = () => {
      throw new DOMException("full", "QuotaExceededError");
    };
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(refuse);
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(refuse);
    vi.spyOn(Storage.prototype, "removeItem").mockImplementation(refuse);
    expect(readSessionStorage("k")).toBeNull();
    expect(() => writeSessionStorage("k", "v")).not.toThrow();
    expect(() => removeSessionStorage("k")).not.toThrow();
  });
});
