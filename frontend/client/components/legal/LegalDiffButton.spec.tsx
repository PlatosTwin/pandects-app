// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { LegalDiffButton } from "@/components/legal/LegalDiffButton";
import { latestLegalChange } from "@/lib/legal-history";

vi.mock("@/components/legal/LegalDiffDialog", () => {
  throw new Error("Failed to fetch dynamically imported module");
});

afterEach(cleanup);

it("keeps the page when the comparison cannot download", async () => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  render(<><input type="checkbox" /><LegalDiffButton change={latestLegalChange("privacy")} /></>);
  fireEvent.click(screen.getByRole("button", { name: /See every edit/ }));
  expect((await screen.findByRole("alert")).textContent).toContain("did not load");
  expect(screen.getByRole("checkbox")).toBeTruthy();
});
