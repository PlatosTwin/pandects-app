// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  readContentsOpen,
  readReadingOptions,
  readTermHighlightMode,
  readTextSize,
  writeContentsOpen,
  writeReadingOptions,
  writeTermHighlightMode,
  writeTextSize,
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

  it("remembers the text size, and reads an unknown one as the default", () => {
    expect(readTextSize()).toBe("medium");
    writeTextSize("large");
    expect(window.localStorage.getItem("pandects.reader.textSize")).toBe("large");
    expect(readTextSize()).toBe("large");
    window.localStorage.setItem("pandects.reader.textSize", "huge");
    expect(readTextSize()).toBe("medium");
  });

  it("leaves the original text styling on by default and remembers both reading tools", () => {
    expect(readReadingOptions()).toEqual({ parentheticals: "normal", largePeriods: false });
    writeReadingOptions({ parentheticals: "fade", largePeriods: true });
    expect(readReadingOptions()).toEqual({ parentheticals: "fade", largePeriods: true });
    writeReadingOptions({ parentheticals: "accent", largePeriods: false });
    expect(readReadingOptions()).toEqual({ parentheticals: "accent", largePeriods: false });
  });

  it("ignores unsupported reading preferences independently", () => {
    writeReadingOptions({ parentheticals: "accent", largePeriods: true });
    window.localStorage.setItem("pandects.reader.parentheticals", "unknown");
    expect(readReadingOptions()).toEqual({ parentheticals: "normal", largePeriods: true });
    window.localStorage.setItem("pandects.reader.largePeriods", "unknown");
    expect(readReadingOptions()).toEqual({ parentheticals: "normal", largePeriods: false });
  });

  it("falls back to the defaults and never throws when storage is blocked", () => {
    blockStorage();
    expect(readContentsOpen()).toBe(true);
    expect(readTermHighlightMode()).toBe("distinctive");
    expect(readReadingOptions()).toEqual({ parentheticals: "normal", largePeriods: false });
    expect(() => writeReadingOptions({ parentheticals: "fade", largePeriods: true })).not.toThrow();
    expect(readTextSize()).toBe("medium");
    expect(() => writeTextSize("small")).not.toThrow();
    expect(() => writeContentsOpen(false)).not.toThrow();
    expect(() => writeTermHighlightMode("off")).not.toThrow();
  });
});
