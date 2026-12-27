// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it } from "vitest";
import Footer from "../Footer";

afterEach(cleanup);

function openMenu() {
  render(
    <MemoryRouter>
      <Footer />
    </MemoryRouter>,
  );
  const trigger = screen.getByText("More");
  fireEvent.click(trigger);
  const menu = trigger.closest("details");
  if (!menu?.open) throw new Error("Footer menu did not open");
  fireEvent(menu, new Event("toggle"));
  return { menu, trigger };
}

describe("More links", () => {
  it("returns focus to More on Escape", () => {
    const { menu, trigger } = openMenu();
    const link = screen.getByRole("link", { name: "Feedback" });
    link.focus();
    fireEvent.keyDown(link, { key: "Escape" });
    expect(menu.open).toBe(false);
    expect(document.activeElement).toBe(trigger);
  });

  it("dismisses on an outside press or a link selection", () => {
    const { menu, trigger } = openMenu();
    fireEvent.pointerDown(document.body);
    expect(menu.open).toBe(false);
    fireEvent.click(trigger);
    fireEvent.click(screen.getByRole("link", { name: "Feedback" }));
    expect(menu.open).toBe(false);
  });

  it("keeps the beta notice trigger reachable when the dialog closes", async () => {
    const { menu } = openMenu();
    const beta = screen.getByRole("button", { name: "Read beta notice" });
    fireEvent.click(beta);
    const dismiss = await screen.findByRole("button", { name: "Got it" });
    fireEvent.pointerDown(dismiss);
    fireEvent.click(dismiss);
    await waitFor(() => expect(document.activeElement).toBe(beta));
    expect(menu.open).toBe(true);
  });
});
