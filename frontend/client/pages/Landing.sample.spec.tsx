// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

vi.mock("@/components/landing/SampleAgreement", () => {
  throw new Error("Failed to fetch dynamically imported module");
});

beforeEach(() => {
  vi.resetModules();
  vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
  vi.spyOn(console, "error").mockImplementation(() => {});
});

afterEach(() => {
  cleanup();
  document.body.innerHTML = "";
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

async function renderPage() {
  const { default: Landing } = await import("./Landing");
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter><Landing /></MemoryRouter>
    </QueryClientProvider>,
  );
}

it("keeps the page and the prerendered sample when the sample's code cannot load", async () => {
  document.body.innerHTML = '<section id="sample"><h2>Prerendered sample</h2></section>';
  await renderPage();
  expect((await screen.findByRole("alert")).textContent).toContain("controls could not load");
  expect(screen.getByRole("heading", { level: 1 }).textContent).toContain("M&A agreements");
  expect(screen.getAllByRole("heading", { name: "Prerendered sample" }).length).toBeGreaterThan(1);
});

it("keeps the page when there is no prerendered sample to show", async () => {
  await renderPage();
  expect(await screen.findByRole("alert")).toBeTruthy();
  expect(screen.getByRole("navigation", { name: "Get the data" })).toBeTruthy();
  expect(document.querySelector(".sample-loading")).toBeNull();
});
