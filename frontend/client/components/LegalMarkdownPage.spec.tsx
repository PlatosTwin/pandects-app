// @vitest-environment jsdom
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { expect, it } from "vitest";
import { LegalMarkdownPage } from "./LegalMarkdownPage";

it("saves the Markdown file and does not open it in place of the page", () => {
  render(
    <MemoryRouter>
      <LegalMarkdownPage title="Terms" pageKey="terms" downloadHref="/legal/terms-of-service.md" markdown={"# Terms\n\nText."} />
    </MemoryRouter>,
  );
  expect(screen.getByRole("link", { name: "Download Terms as Markdown" }).hasAttribute("download")).toBe(true);
});
