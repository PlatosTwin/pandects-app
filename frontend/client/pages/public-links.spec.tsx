import { createElement, type ComponentType } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { describe, expect, it } from "vitest";
import { AuthContext } from "@/contexts/AuthContext";
import About from "./About";
import Feedback from "./Feedback";
import Landing from "./Landing";
import Support from "./Support";
import { GITHUB_URL } from "@/components/navigation-links";
import Footer from "@/components/Footer";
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
    retrySession: async () => undefined,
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

// The footer exposes the research pages even before the header menus hydrate.
function PublicHome() {
  return (
    <>
      <Landing />
      <Footer />
    </>
  );
}

describe.each([
  ["Landing", PublicHome, ["/agreement-index", "/bulk-data", "/search", "/taxonomy"]],
  ["About", About, ["/agreement-index", "/bulk-data"]],
  ["Feedback", Feedback, [`${GITHUB_URL}/issues`, `${GITHUB_URL}/blob/main/CONTRIBUTING.md`]],
  ["Support", Support, [GITHUB_URL, `${GITHUB_URL}/issues`, "https://www.buymeacoffee.com/nmbogdan"]],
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
