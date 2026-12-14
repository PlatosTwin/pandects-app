// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import { readLocalStorage, removeLocalStorage, writeLocalStorage } from "./storage";

afterEach(() => {
  vi.restoreAllMocks();
  window.localStorage.clear();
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
});
