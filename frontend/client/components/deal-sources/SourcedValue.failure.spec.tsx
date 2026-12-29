// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { SourcedValue } from "./SourcedValue";

vi.mock("./SourceCard", () => { throw new Error("Failed to fetch dynamically imported module"); });
vi.mock("@/lib/logger", () => ({ logger: { error: vi.fn(), warn: vi.fn() } }));
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

it("says so when the card cannot load", async () => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  const source = { field: "purpose", url: "https://example.com/", published_at: null, quote: null };
  render(<SourcedValue label="Purpose" sources={[source]}>Strategic</SourcedValue>);
  fireEvent.click(screen.getByRole("button"));
  expect((await screen.findByRole("alert")).textContent).toBe("The sources did not load. Reload the page to try again.");
});
