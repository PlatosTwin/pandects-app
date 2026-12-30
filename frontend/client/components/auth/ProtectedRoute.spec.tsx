// @vitest-environment jsdom
import { Suspense } from "react";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { PROVIDER_NEXT_KEY } from "@/lib/auth-next";
import { ROUTES } from "@/lib/routes";

const session = vi.hoisted(() => ({ status: "anonymous" }));
vi.mock("@/hooks/use-auth", () => ({ useAuth: () => session }));
vi.mock("@/pages/Account", () => ({ default: () => "Private page" }));
vi.mock("@/pages/AccountSettings", () => ({ default: () => "Private page" }));
vi.mock("@/pages/SavedExcerpts", () => ({ default: () => "Private page" }));
vi.mock("@/pages/Favorites", () => ({ default: () => "Private page" }));
vi.mock("@/pages/OAuthConsent", () => ({ default: () => "Private page" }));

afterEach(() => {
  cleanup();
  window.sessionStorage.clear();
});

function Login() {
  return <p>{new URLSearchParams(useLocation().search).get("next")}</p>;
}

it.each([
  ["/agreements/a1?q=fee#s2", "/agreements/a1?q=fee#s2"],
  ["/sources-methods?x=1#labels", "/sources-methods?x=1"],
  ["/authors", "/authors"],
  ["/", "/account"],
  ["/?utm_source=x", "/account"],
  ["/login?next=%2Foauth%2Fauthorize%3Fclient_id%3Da%26state%3Ds", "/oauth/authorize?client_id=a&state=s"],
  ["/signup?next=%2Fsearch#main-content", "/search"],
  ["/verify-email?user_id=u1&code=secret&next=%2Fsearch", "/search"],
  ["/login?next=%2F%2Fevil.example", "/account"],
  ["/login", "/account"],
  ["/?next=%2Fsearch", "/account"],
  ["/reset-password/confirm", "/account"],
  ["/auth/zitadel/callback", "/account"],
  ["//evil.example", "/account"],
])("returns a guest who pressed Sign in on %s to %s", async (from, destination) => {
  pressedSignInOn(from);
  await screen.findByText(destination);
});

function pressedSignInOn(from: string) {
  session.status = "anonymous";
  const Page = ROUTES.find(route => route.path === "/account")!.component;
  render(
    <MemoryRouter initialEntries={[{ pathname: "/account", state: { next: from } }]}>
      <Suspense fallback="Loading">
        <Routes>
          <Route path="/account" element={<Page />} />
          <Route path="/login" element={<Login />} />
        </Routes>
      </Suspense>
    </MemoryRouter>,
  );
}

it("returns a guest who pressed Sign in on the provider callback to the destination of that sign-in", async () => {
  window.sessionStorage.setItem(PROVIDER_NEXT_KEY, "/search?q=fee");
  pressedSignInOn("/auth/zitadel/callback");
  await screen.findByText("/search?q=fee");
});

it.each(["/account", "/account/settings", "/account/excerpts", "/favorites", "/oauth/consent"])(
  "checks the session on %s and preserves the full return URL for guests",
  async (path) => {
    const Page = ROUTES.find(route => route.path === path)!.component;
    const destination = path + "?tab=details#active";
    const visit = () => render(
      <MemoryRouter initialEntries={[destination]}>
        <Suspense fallback="Loading">
          <Routes>
            <Route path={path} element={<Page />} />
            <Route path="/login" element={<Login />} />
          </Routes>
        </Suspense>
      </MemoryRouter>,
    );
    session.status = "anonymous";
    const guest = visit();
    await screen.findByText(destination);
    expect(screen.queryByText("Private page")).toBeNull();
    guest.unmount();
    session.status = "authenticated";
    visit();
    await screen.findByText("Private page");
  },
);
