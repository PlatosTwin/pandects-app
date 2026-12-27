import { createElement, type ComponentType } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { describe, expect, it } from "vitest";
import { AuthContext } from "@/contexts/AuthContext";
import About from "./About";
import Landing from "./Landing";
import NotFound from "./NotFound";

type AuthStatus = "loading" | "anonymous" | "authenticated";

function render(page: ComponentType, status: AuthStatus) {
  const value = {
    status,
    user:
      status === "authenticated"
        ? { id: "u1", email: "member@example.com" }
        : null,
    session_token: null,
    wakePending: false,
    refresh: async () => undefined,
    logout: () => undefined,
  };
  return renderToStaticMarkup(
    createElement(
      QueryClientProvider,
      { client: new QueryClient() },
      createElement(
        AuthContext.Provider,
        { value },
        createElement(MemoryRouter, null, createElement(page)),
      ),
    ),
  );
}

describe.each([
  ["Landing", Landing, ["/agreement-index", "/bulk-data", "/search", "/taxonomy"]],
  ["About", About, ["/agreement-index", "/bulk-data"]],
  ["NotFound", NotFound, ["/search"]],
] as const)("%s public links", (_name, page, links) => {
  it.each(["anonymous", "loading", "authenticated"] as const)(
    "offers public pages when auth is %s",
    (status) => {
      const markup = render(page, status);
      const paths = [...markup.matchAll(/href="([^"]+)"/g)].map(
        (match) => match[1].split(/[?#]/)[0],
      );
      expect(paths).toEqual(expect.arrayContaining([...links]));
    },
  );
});
