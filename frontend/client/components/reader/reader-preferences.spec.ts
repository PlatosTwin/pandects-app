// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  readContentsOpen,
  readTermHighlightMode,
  writeContentsOpen,
  writeTermHighlightMode,
} from "./reader-preferences";

afterEach(() => {
  vi.restoreAllMocks();
  window.localStorage.clear();
});

function blockStorage() {
  vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
    throw new Error("blocked");
  });
  vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
    throw new Error("blocked");
  });
}

describe("reader preferences", () => {
  it("remembers the contents panel and the term mode under their keys", () => {
    expect(readContentsOpen()).toBe(true);
    expect(readTermHighlightMode()).toBe("distinctive");
    writeContentsOpen(false);
    writeTermHighlightMode("all");
    expect(window.localStorage.getItem("pandects.reader.contentsOpen")).toBe("0");
    expect(window.localStorage.getItem("pandects.reader.terms")).toBe("all");
    expect(readContentsOpen()).toBe(false);
    expect(readTermHighlightMode()).toBe("all");
    writeContentsOpen(true);
    expect(readContentsOpen()).toBe(true);
  });

  it("reads an unknown term mode as the default", () => {
    window.localStorage.setItem("pandects.reader.terms", "loud");
    expect(readTermHighlightMode()).toBe("distinctive");
  });

  it("falls back to the defaults and never throws when storage is blocked", () => {
    blockStorage();
    expect(readContentsOpen()).toBe(true);
    expect(readTermHighlightMode()).toBe("distinctive");
    expect(() => writeContentsOpen(false)).not.toThrow();
    expect(() => writeTermHighlightMode("off")).not.toThrow();
  });
});
