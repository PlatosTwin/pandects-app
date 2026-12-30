// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { OverviewMetricLabel } from "./OverviewTooltips";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it.each([
  ["metadata-coverage", "Metadata coverage details by field"],
  ["awaiting", "Awaiting validation details"],
])("lets a keyboard user enter and scroll the long %s help", async (metricKey, name) => {
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
  render(
    <OverviewMetricLabel
      label="Metric"
      metricKey={metricKey}
      statusSummaryMetadataFieldCoverage={[]}
      xmlAwaitingValidationPct={null}
    />,
  );
  fireEvent.click(screen.getByRole("button", { name }));
  const help = await screen.findByRole("dialog", { name });
  expect(help.className).toContain("overflow-y-auto");
  expect(help.contains(document.activeElement)).toBe(true);
});
