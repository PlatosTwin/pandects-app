// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { NoteTextarea } from "./NoteTextarea";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function openNote(coarse: boolean) {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: coarse && query === "(pointer: coarse)", addEventListener() {}, removeEventListener() {},
  }));
  const onSave = vi.fn();
  render(<NoteTextarea aria-label="Note" saving={false} onSave={onSave} />);
  const note = screen.getByRole("textbox");
  /** True when the key keeps its usual effect, which is a new line. */
  const press = (keys: KeyboardEventInit) => fireEvent.keyDown(note, { key: "Enter", ...keys });
  return { note, onSave, press };
}

it("makes a new line with Return on a touch screen, and names no key", () => {
  const { note, onSave, press } = openNote(true);
  expect(press({})).toBe(true);
  expect(press({ shiftKey: true })).toBe(true);
  expect(onSave).not.toHaveBeenCalled();
  expect(screen.queryByText(/Enter/)).toBeNull();
  expect(note.hasAttribute("aria-describedby")).toBe(false);
});

it.each([{ metaKey: true }, { ctrlKey: true }])("saves with %o from the keyboard of a tablet", (keys) => {
  const { onSave, press } = openNote(true);
  expect(press({ ...keys, isComposing: true })).toBe(true);
  expect(onSave).not.toHaveBeenCalled();
  expect(press(keys)).toBe(false);
  expect(onSave).toHaveBeenCalledOnce();
});

it("saves with Enter when the main pointer is a mouse, and says so", () => {
  const { note, onSave, press } = openNote(false);
  expect(press({ shiftKey: true })).toBe(true);
  expect(press({})).toBe(false);
  expect(onSave).toHaveBeenCalledOnce();
  expect(note.getAttribute("aria-describedby")).toBe(screen.getByText("Enter to save · Shift+Enter for a new line").id);
});
