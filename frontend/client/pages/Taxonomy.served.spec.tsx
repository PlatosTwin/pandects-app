// @vitest-environment jsdom
/** The prerendered Taxonomy page names the clause types, and the browser keeps them until the tree loads. */
import type { ReactNode } from "react";
import { act } from "react";
import { hydrateRoot } from "react-dom/client";
import { renderToString } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";

import { TaxonomyPage } from "./Taxonomy";

const OUTLINE = '<ul><li class="py-1">Conditions to Closing</li></ul>';
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

afterEach(() => {
  document.body.innerHTML = "";
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

it.each([
  { url: "/taxonomy", kept: true },
  { url: "/taxonomy?tab=tax", kept: false },
])("takes the served list over from the page at $url", async ({ url, kept }) => {
  vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
  window.matchMedia = (query: string) => ({
    matches: false, media: query, addEventListener: () => undefined, removeEventListener: () => undefined,
  }) as unknown as MediaQueryList;
  const app = (page: ReactNode) => (
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={[url]}>{page}</MemoryRouter>
    </QueryClientProvider>
  );
  const container = document.body.appendChild(document.createElement("div"));
  container.innerHTML = renderToString(app(<TaxonomyPage outline={OUTLINE} />));
  // The page's script runs when the served HTML is already there.
  vi.resetModules();
  const { default: Loaded } = await import("./Taxonomy");
  const errors = vi.spyOn(console, "error").mockImplementation(() => {});

  const root = await act(async () => hydrateRoot(container, app(<Loaded />)));

  expect(container.textContent?.includes("Conditions to Closing")).toBe(kept);
  expect(errors).not.toHaveBeenCalled();
  act(() => root.unmount());
});
