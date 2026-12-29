// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { readHistoryState } from "@/components/reader/use-reader-history";
import { sectionSelector } from "@/components/reader/use-reader-jump";

describe("sectionSelector", () => {
  it("escapes uuids so any value finds its section", () => {
    document.body.innerHTML = "";
    const uuids = ["plain-uuid", 'with"quote', "back\\slash", "a]b"];
    for (const uuid of uuids) {
      const element = document.createElement("div");
      element.setAttribute("data-section-uuid", uuid);
      document.body.appendChild(element);
    }
    for (const uuid of uuids) {
      expect(document.querySelector(sectionSelector(uuid))?.getAttribute("data-section-uuid")).toBe(
        uuid,
      );
    }
  });
});

describe("readHistoryState", () => {
  it("returns the same object for reader state and keeps other keys", () => {
    const state = { readerY: 120, readerJump: "s-1", readerBack: "Section 5.2(c)", other: 1 };
    expect(readHistoryState(state)).toBe(state);
    expect(readHistoryState({})).toEqual({});
  });

  it("returns null for missing, non-object or mistyped state", () => {
    expect(readHistoryState(null)).toBeNull();
    expect(readHistoryState(undefined)).toBeNull();
    expect(readHistoryState("state")).toBeNull();
    expect(readHistoryState({ readerY: "120" })).toBeNull();
    expect(readHistoryState({ readerSource: { kind: "xref", id: "0", top: NaN } })).toBeNull();
    expect(readHistoryState({ readerSource: { kind: "other", id: "0", top: 80 } })).toBeNull();
    expect(readHistoryState({ readerJump: 3 })).toBeNull();
    expect(readHistoryState({ readerBack: false })).toBeNull();
  });
});
