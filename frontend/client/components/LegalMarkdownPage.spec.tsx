// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it } from "vitest";
import { textLinkClass } from "@/components/ui/text-link";
import { LegalMarkdownPage } from "./LegalMarkdownPage";

afterEach(cleanup);

it("saves the Markdown file and does not open it in place of the page", () => {
  render(
    <MemoryRouter>
      <LegalMarkdownPage title="Terms" pageKey="terms" downloadHref="/legal/terms-of-service.md" markdown={"# Terms\n\nText."} />
    </MemoryRouter>,
  );
  expect(screen.getByRole("link", { name: "Download Terms as Markdown" }).hasAttribute("download")).toBe(true);
});

it("lists the related links in one sentence, each underlined", () => {
  const { container } = render(
    <MemoryRouter>
      <LegalMarkdownPage
        title="ODbL Data License"
        markdown="Text."
        relatedLinks={[
          { to: "/license", label: "License overview" },
          { to: "/terms", label: "Terms of Service" },
          { to: "/privacy-policy", label: "Privacy Policy" },
        ]}
      />
    </MemoryRouter>,
  );
  expect(container.textContent).toContain("Also see our License overview, Terms of Service, and Privacy Policy.");
  for (const name of ["License overview", "Terms of Service", "Privacy Policy"]) {
    expect(screen.getByRole("link", { name }).className).toBe(textLinkClass);
  }
});
