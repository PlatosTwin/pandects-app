// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { ShareButton } from "./ShareButton";

const section = {
  kind: "section",
  title: "A & B (2023)",
  detail: "§ 7.3 <Fees>",
  path: "/agreements/A?focusSectionUuid=s",
} as const;
const url = window.location.origin + section.path;
const text = [section.title, section.detail, url].join("\n");
const click = (name: string) => fireEvent.click(screen.getByRole("button", { name }));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  Reflect.deleteProperty(navigator, "clipboard");
  Reflect.deleteProperty(navigator, "share");
});

it("offers HTML and plain text together and escapes the heading and parties", async () => {
  const write = vi.fn();
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { write } });
  vi.stubGlobal("ClipboardItem", class {
    constructor(readonly data: Record<string, Blob>) {}
  });
  render(<ShareButton {...section} />);
  click("Cite section");
  click("Copy reference");
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  const data = write.mock.calls[0][0][0].data;
  expect(await data["text/plain"].text()).toBe(text);
  expect(await data["text/html"].text()).toBe(
    `<strong>A &amp; B (2023)</strong><br>§ 7.3 &lt;Fees&gt;<br><a href="${url}">Read § 7.3 on Pandects</a>`,
  );
});

it("copies a usable URL along with the reference on text-only clipboards", async () => {
  const writeText = vi.fn();
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
  render(<ShareButton {...section} />);
  click("Cite section");
  click("Copy reference");
  await waitFor(() => expect(writeText).toHaveBeenCalledWith(text));
});

it("keeps the menu usable when the native sheet is canceled and encodes external links", async () => {
  const share = vi.fn().mockRejectedValue(new DOMException("Canceled", "AbortError"));
  Object.defineProperty(navigator, "share", { configurable: true, value: share });
  render(<ShareButton {...section} />);
  click("Cite section");
  const email = new URL(screen.getByRole("link", { name: "Email" }).getAttribute("href")!);
  expect(email.searchParams.get("body")).toBe([section.title, section.detail, "", url].join("\r\n"));
  const linkedIn = new URL(screen.getByRole("link", { name: /LinkedIn/ }).getAttribute("href")!);
  expect(linkedIn.searchParams.get("url")).toBe(url);
  click("Share via…");
  await waitFor(() => expect(share).toHaveBeenCalledWith(expect.objectContaining({ url })));
  expect(screen.getByRole("button", { name: "Copy reference" })).toBeTruthy();
});

it("opens the phone share sheet directly and falls back to the menu if sharing is blocked", async () => {
  const share = vi.fn().mockRejectedValue(new DOMException("Blocked", "NotAllowedError"));
  Object.defineProperty(navigator, "share", { configurable: true, value: share });
  vi.stubGlobal("matchMedia", () => ({ matches: true }));
  render(<ShareButton kind="agreement" title="Acme" detail="2023" path="/agreements/A" />);
  click("Share agreement");
  expect(share).toHaveBeenCalledWith(expect.objectContaining({ url: window.location.origin + "/agreements/A" }));
  expect(await screen.findByRole("button", { name: "Copy link" })).toBeTruthy();
});
