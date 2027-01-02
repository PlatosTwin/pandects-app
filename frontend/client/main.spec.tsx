// @vitest-environment jsdom
import { expect, it, vi } from "vitest";

const keepFocusClearOfBars = vi.hoisted(() => vi.fn());
vi.mock("@/lib/clear-focus", () => ({ keepFocusClearOfBars }));
vi.mock("@/App", () => ({ App: () => null }));

it("loads the focus helper with the app", async () => {
  document.body.innerHTML = '<div id="root"></div>';
  await import("./main");
  await vi.waitFor(() => expect(keepFocusClearOfBars).toHaveBeenCalledOnce(), { timeout: 3000 });
});
