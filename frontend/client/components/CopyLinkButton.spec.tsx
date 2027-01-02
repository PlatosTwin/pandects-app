// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { CopyLinkButton } from "./CopyLinkButton";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("copies in one click even when device sharing is available", async () => {
  const share = vi.fn();
  const writeText = vi.fn();
  vi.stubGlobal("navigator", { clipboard: { writeText }, share });
  render(<CopyLinkButton path={() => "/agreements/A"} label="Copy link" />);
  fireEvent.click(screen.getByRole("button", { name: "Copy link" }));
  expect(writeText).toHaveBeenCalledExactlyOnceWith(window.location.origin + "/agreements/A");
  expect(share).not.toHaveBeenCalled();
  expect(await screen.findByText("Link copied")).toBeTruthy();
});

it("allows retry after a denied clipboard write", async () => {
  const writeText = vi.fn().mockRejectedValueOnce(new Error("Denied"));
  vi.stubGlobal("navigator", { clipboard: { writeText } });
  render(<CopyLinkButton path={() => "/search"} label="Copy search link" />);
  const button = screen.getByRole("button");
  fireEvent.click(button);
  expect(await screen.findByText("Copy failed")).toBeTruthy();
  fireEvent.click(button);
  expect(await screen.findByText("Link copied")).toBeTruthy();
});

it("does not build or copy a stale link while disabled", () => {
  const path = vi.fn(() => "/search");
  render(<CopyLinkButton path={path} label="Copy search link" disabled />);
  fireEvent.click(screen.getByRole("button"));
  expect(path).not.toHaveBeenCalled();
});
