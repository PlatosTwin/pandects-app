// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CounselNames, EntityName } from "./EntityName";

vi.mock("@/hooks/use-entities", () => ({
  useEntityNames: () => ({
    data: {
      companies: { "Acme Inc.": "acme-inc" },
      firms: { "Cooley LLP": "cooley", "Jones Day": "jones-day" },
      company_exceptions: { "other-acme": ["Acme Inc."] },
    },
  }),
}));

afterEach(cleanup);

const show = (node: React.ReactNode) => render(<MemoryRouter>{node}</MemoryRouter>);

describe("EntityName", () => {
  it("links a name that has a profile and leaves others plain", () => {
    show(<><EntityName kind="company" name="Acme Inc." /><EntityName kind="company" name="Other Co" /></>);
    expect(screen.getByRole("link", { name: "Acme Inc." }).getAttribute("href")).toBe("/intel/company/acme-inc");
    expect(screen.queryByRole("link", { name: "Other Co" })).toBeNull();
  });

  it("keeps the kinds apart and ignores object properties", () => {
    show(<><EntityName kind="firm" name="Acme Inc." /><EntityName kind="company" name="constructor" /></>);
    expect(screen.queryByRole("link")).toBeNull();
  });

  it("leaves the profile's own name plain", () => {
    show(<EntityName kind="company" name="Acme Inc." except="acme-inc" />);
    expect(screen.queryByRole("link")).toBeNull();
  });

  it("leaves a name plain in an agreement where it means another company", () => {
    show(<><EntityName kind="company" name="Acme Inc." agreement="other-acme" /></>);
    expect(screen.queryByRole("link")).toBeNull();
    show(<EntityName kind="company" name="Acme Inc." agreement="elsewhere" />);
    expect(screen.getByRole("link", { name: "Acme Inc." })).toBeTruthy();
  });

  it("links each firm in a stored counsel string", () => {
    show(<p><CounselNames names="Cooley LLP; Unknown LLP; Jones Day" /></p>);
    expect(screen.getAllByRole("link").map((link) => link.textContent)).toEqual(["Cooley LLP", "Jones Day"]);
    expect(screen.getByRole("paragraph").textContent).toBe("Cooley LLP; Unknown LLP; Jones Day");
  });

  it("links each listed company and keeps the text as printed", () => {
    show(<p><EntityName kind="company" name="Other Co; Acme Inc." /></p>);
    expect(screen.getAllByRole("link").map((link) => link.textContent)).toEqual(["Acme Inc."]);
    expect(screen.getByRole("paragraph").textContent).toBe("Other Co; Acme Inc.");
  });

  it("says what the link opens when it takes focus", async () => {
    show(<EntityName kind="firm" name="Cooley LLP" />);
    screen.getByRole("link").focus();
    expect((await screen.findByRole("tooltip")).textContent).toBe("Click to see firm intel");
  });
});
