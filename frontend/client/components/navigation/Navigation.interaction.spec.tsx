// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AuthContext } from "@/contexts/AuthContext";
import { THEME_STORAGE_KEY } from "@/lib/theme";
import { lazy } from "react";
import { DeferredMenu, type MenuProps } from "./DeferredMenu";
import Navigation from "./Navigation";

function ReturnTo() {
  return <output>{useLocation().state?.next}</output>;
}

function renderHeader(desktop: boolean) {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: desktop && query === "(min-width: 821px)",
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));

  const logout = vi.fn();
  const header = (authenticated: boolean) => (
    <AuthContext.Provider
      value={{
        status: authenticated ? "authenticated" : "loading",
        user: authenticated ? { id: "u1", email: "member@example.org" } : null,
        session_token: null,
        wakePending: false,
        refresh: async () => undefined,
        retrySession: async () => undefined,
        logout,
      }}
    >
      <MemoryRouter initialEntries={["/search?q=fee#results"]}>
        <Navigation />
        <ReturnTo />
        <main id="main-content" tabIndex={-1} />
      </MemoryRouter>
    </AuthContext.Provider>
  );
  const { rerender } = render(header(false));
  return { authenticate: () => rerender(header(true)), logout };
}

afterEach(() => {
  cleanup();
  localStorage.removeItem(THEME_STORAGE_KEY);
  document.documentElement.classList.remove("dark");
  document.documentElement.style.removeProperty("color-scheme");
  vi.unstubAllGlobals();
});

describe("Header first interaction", () => {
  it("switches to the compact menu when enlarged text no longer fits the wide layout", async () => {
    let resize!: (height: number) => void;
    vi.stubGlobal("ResizeObserver", class {
      constructor(callback: ResizeObserverCallback) {
        resize = (height) => callback([{ contentRect: new DOMRect(0, 0, 740, height) } as ResizeObserverEntry], this);
      }
      observe() {}
      unobserve() {}
      disconnect() {}
    });
    renderHeader(true);
    act(() => resize(96));
    expect(screen.queryByRole("button", { name: "Data" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Open menu" }));
    expect(await screen.findByRole("link", { name: "Sign in" })).toBeTruthy();
  });

  it("keeps Tab focus on the same control when a slow menu finishes loading", async () => {
    let finish!: () => void;
    const ready = new Promise<void>((resolve) => { finish = resolve; });
    const Menu = lazy(async () => {
      await ready;
      return { default: ({ trigger }: MenuProps) => trigger };
    });
    render(
      <DeferredMenu trigger={<button>Data</button>}>
        {(props) => <Menu {...props} />}
      </DeferredMenu>,
    );
    screen.getByRole("button", { name: "Data" }).focus();
    await act(async () => finish());
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Data" }));
  });

  it("opens Data from the keyboard even while the menu loads and restores focus on Escape", async () => {
    renderHeader(true);
    const data = screen.getByRole("button", { name: "Data" });
    data.focus();
    fireEvent.keyDown(data, { key: "ArrowDown" });
    const bulk = await screen.findByRole("menuitem", { name: "Bulk data" });
    expect(bulk.getAttribute("href")).toBe("/bulk-data");
    const sources = screen.getByRole("menuitem", { name: "Sources & methods" });
    expect(sources.nextElementSibling?.getAttribute("role")).toBe("separator");
    expect(sources.nextElementSibling?.nextElementSibling?.textContent).toMatch(/^Changelog/);
    fireEvent.keyDown(bulk, { key: "Escape" });
    await waitFor(() => {
      expect(document.activeElement).toBe(screen.getByRole("button", { name: "Data" }));
    });
  });

  it.each([true, false])("remembers the page that Sign in was pressed on (desktop %s)", async (desktop) => {
    renderHeader(desktop);
    if (!desktop) fireEvent.click(screen.getByRole("button", { name: "Open menu" }));
    fireEvent.click(await screen.findByRole("link", { name: "Sign in" }));
    expect(await screen.findByText("/search?q=fee#results")).toBeTruthy();
  });

  it("keeps the theme control in the compact bar and applies the selected theme", async () => {
    renderHeader(false);
    const theme = screen.getByRole("button", { name: "Theme: Light" });
    fireEvent.keyDown(theme, { key: "ArrowDown" });
    fireEvent.click(await screen.findByRole("menuitemradio", { name: "Dark" }));
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(screen.getByRole("button", { name: "Theme: Dark" })).toBeTruthy();
  });

  it("shows account actions only after the session resolves and keeps sign out working", async () => {
    const { authenticate, logout } = renderHeader(true);
    const search = screen.getByRole("link", { name: "Search" });
    expect(screen.getByRole("link", { name: "Sign in" }).getAttribute("href")).toBe("/account");
    authenticate();
    expect(screen.getByRole("link", { name: "Search" })).toBe(search);
    expect(screen.queryByRole("link", { name: "Sign in" })).toBeNull();
    const account = screen.getByRole("button", { name: /Account menu/ });
    fireEvent.keyDown(account, { key: "ArrowDown" });
    fireEvent.click(await screen.findByRole("menuitem", { name: "Sign out" }));
    expect(logout).toHaveBeenCalledTimes(1);
  });

  it("opens the phone menu on the first tap and resolves account actions inside the sheet", async () => {
    const { authenticate } = renderHeader(false);
    expect(screen.queryByRole("link", { name: "Sign in" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Open menu" }));
    const link = await screen.findByRole("link", { name: "Sign in" });
    expect(link.getAttribute("href")).toBe("/account");
    const sources = screen.getByRole("link", { name: "Sources & methods" });
    expect(sources.nextElementSibling?.tagName).toBe("HR");
    expect(sources.nextElementSibling?.nextElementSibling?.textContent).toMatch(/^Changelog/);
    authenticate();
    expect(screen.queryByRole("link", { name: "Sign in" })).toBeNull();
    expect(screen.getByRole("link", { name: "Favorites" }).getAttribute("href")).toBe("/favorites");
  });

  it("moves focus to the page after a phone menu link, and back to the menu button without one", async () => {
    renderHeader(false);
    const open = async () => {
      fireEvent.click(screen.getByRole("button", { name: "Open menu" }));
      return screen.findByRole("dialog");
    };
    const menuButton = () => screen.getByRole("button", { name: "Open menu" });

    fireEvent.keyDown(await open(), { key: "Escape" });
    await waitFor(() => expect(document.activeElement).toBe(menuButton()));

    await open();
    fireEvent.click(screen.getByRole("link", { name: "Bulk data" }));
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("main")));

    // Neither the earlier visit, a theme change nor a link in a new tab leaves this page.
    const menu = await open();
    fireEvent.click(screen.getByRole("button", { name: "Dark" }));
    fireEvent.keyDown(menu, { key: "Escape" });
    await waitFor(() => expect(document.activeElement).toBe(menuButton()));
    await open();
    fireEvent.click(screen.getByRole("link", { name: "Bulk data" }), { metaKey: true });
    await waitFor(() => expect(document.activeElement).toBe(menuButton()));
  });

  it.each([["Data", "Bulk data"], ["Account menu for member@example.org", "Favorites"]])("moves focus to the page after a link in the menu %s", async (menu, link) => {
    renderHeader(true).authenticate();
    const button = screen.getByRole("button", { name: menu });
    button.focus();
    fireEvent.keyDown(button, { key: "ArrowDown" });
    fireEvent.click(await screen.findByRole("menuitem", { name: link }));
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("main")));
  });
});
