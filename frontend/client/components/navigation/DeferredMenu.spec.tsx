// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { lazy } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { DeferredMenu } from "./DeferredMenu";

function swallow(event: ErrorEvent) {
  event.preventDefault();
}

beforeEach(() => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  window.addEventListener("error", swallow);
  // jsdom has no native modal support.
  Object.assign(HTMLDialogElement.prototype, {
    showModal(this: HTMLDialogElement) { this.open = true; },
    close(this: HTMLDialogElement) {
      this.open = false;
      this.dispatchEvent(new Event("close"));
    },
  });
});

afterEach(() => {
  cleanup();
  window.removeEventListener("error", swallow);
  Reflect.deleteProperty(HTMLDialogElement.prototype, "showModal");
  Reflect.deleteProperty(HTMLDialogElement.prototype, "close");
  vi.restoreAllMocks();
});

describe("DeferredMenu import failure", () => {
  it.each([false, true])("keeps the page and offers recovery on demand (opened while loading = %s)", async (opened) => {
    let reject!: (error: Error) => void;
    const Menu = lazy(() => new Promise<never>((_, fail) => { reject = fail; }));
    render(
      <ErrorBoundary>
        <DeferredMenu trigger={<button>Explore</button>}>
          {() => <Menu />}
        </DeferredMenu>
        <input aria-label="Draft" />
      </ErrorBoundary>,
    );
    const draft = screen.getByRole("textbox");
    fireEvent.change(draft, { target: { value: "unsaved changes" } });
    const openMenu = () => fireEvent.click(screen.getByRole("button", { name: "Explore" }));
    if (opened) openMenu();
    await act(async () => {
      const payload = new Error("Missing module");
      window.dispatchEvent(Object.assign(new Event("vite:preloadError"), { payload }));
      reject(payload);
    });
    expect(screen.getByRole("textbox")).toBe(draft);
    if (!opened) {
      expect(screen.queryByRole("dialog")).toBeNull();
      openMenu();
    }
    expect(screen.getByRole("dialog", { name: "Menu unavailable" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Reload page" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(screen.getByDisplayValue("unsaved changes")).toBe(draft);
    openMenu();
    expect(screen.getByRole("dialog")).toBeTruthy();
  });
});
