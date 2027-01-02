// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { DocsTableOfContents } from "./DocsTableOfContents";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

it("selects a short final section only at the end of a scrollable document", () => {
  let reportReading!: (target: Element) => void;
  vi.stubGlobal("IntersectionObserver", class {
    constructor(callback: (entries: Pick<IntersectionObserverEntry, "target" | "isIntersecting">[]) => void) {
      reportReading = (target) => callback([{ target, isIntersecting: true }]);
    }
    observe() {}
    disconnect() {}
  });
  vi.spyOn(document.documentElement, "clientHeight", "get").mockReturnValue(720);
  const height = vi.spyOn(document.documentElement, "scrollHeight", "get").mockReturnValue(1720);
  const items = [
    { id: "overview", label: "Overview" },
    { id: "credits", label: "Credits" },
    { id: "cite-pandects", label: "Cite Pandects" },
  ];
  render(
    <>
      <DocsTableOfContents items={items} />
      {items.map(({ id }) => <section id={id} key={id} />)}
    </>,
  );
  const current = () => screen.getByRole("link", { current: "location" }).textContent;
  const credits = document.getElementById("credits")!;
  act(() => reportReading(credits));
  expect(current()).toBe("Credits");
  vi.stubGlobal("scrollY", 999.75);
  fireEvent.scroll(window);
  act(() => reportReading(credits));
  expect(current()).toBe("Cite Pandects");
  vi.stubGlobal("scrollY", 950);
  fireEvent.scroll(window);
  expect(current()).toBe("Credits");
  height.mockReturnValue(720);
  vi.stubGlobal("scrollY", 0);
  fireEvent.resize(window);
  expect(current()).toBe("Credits");
});
