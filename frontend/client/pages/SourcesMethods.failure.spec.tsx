// @vitest-environment jsdom
/** The model tables and their figures load in files of their own. Either kind can fail. */
import { cleanup, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const swallow = (event: ErrorEvent) => event.preventDefault();
const missing = () => { throw new TypeError("Failed to fetch dynamically imported module"); };
const TABLES = ["ClassifierEvalMetrics", "NerEvalMetrics", "ExhibitEvalMetrics"];

beforeEach(() => {
  vi.resetModules();
  vi.spyOn(console, "error").mockImplementation(() => {});
  window.addEventListener("error", swallow);
  vi.stubGlobal("requestIdleCallback", (run: () => void) => setTimeout(run));
  vi.stubGlobal("cancelIdleCallback", clearTimeout);
  vi.stubGlobal("matchMedia", (media: string) => ({
    matches: false, media, addEventListener() {}, removeEventListener() {},
  }));
});
afterEach(() => {
  cleanup();
  window.removeEventListener("error", swallow);
  vi.doUnmock("./sources-methods/sources-methods-metrics");
  for (const name of TABLES) vi.doUnmock(`@/components/eval-metrics/${name}`);
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it.each([
  ["the figures", ["./sources-methods/sources-methods-metrics"]],
  ["the tables", TABLES.map((name) => `@/components/eval-metrics/${name}`)],
])("keeps the page and says so when %s do not load", async (_name, files) => {
  for (const file of files) vi.doMock(file, missing);
  const { default: SourcesMethods } = await import("./SourcesMethods");
  const { container } = render(<MemoryRouter><SourcesMethods /></MemoryRouter>);
  expect(await screen.findAllByText("This table could not load.")).toHaveLength(3);
  expect(container.querySelectorAll(".animate-pulse, [data-slot=skeleton]")).toHaveLength(0);
  expect(screen.getByRole("heading", { level: 1, name: "Sources & methods" })).toBeTruthy();
  expect(screen.getByRole("heading", { name: "Tagging model" })).toBeTruthy();
});
