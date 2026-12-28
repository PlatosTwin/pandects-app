// @vitest-environment jsdom
/**
 * Locks the rendered markup of the agreement index overview, including the
 * help tooltips' content and props and the data each chart receives. The
 * numbers on this page are public, so any change to a count, a percent or a
 * class string shows up here as a snapshot diff.
 */
import type { ReactNode } from "react";
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type {
  AgreementDealTypeSummaryResponse,
  AgreementStatusSummaryResponse,
} from "@shared/insights";

const statusSummary = vi.fn();
const dealTypesSummary = vi.fn();
vi.mock("@/hooks/use-insights", () => ({
  useAgreementStatusSummary: () => statusSummary(),
  useAgreementDealTypesSummary: (options: { enabled: boolean }) => dealTypesSummary(options),
}));
vi.mock("@/hooks/use-mobile", () => ({ useIsMobile: () => false }));
vi.mock("@/components/ui/adaptive-tooltip", () => ({
  AdaptiveTooltip: (props: {
    trigger: ReactNode;
    content: ReactNode;
    tooltipProps?: unknown;
    popoverProps?: unknown;
    delayDuration?: number;
  }) => (
    <span
      data-mock="adaptive-tooltip"
      data-tooltip-props={JSON.stringify(props.tooltipProps)}
      data-popover-props={JSON.stringify(props.popoverProps)}
      data-delay={String(props.delayDuration)}
    >
      {props.trigger}
      <span data-mock="tooltip-content">{props.content}</span>
    </span>
  ),
}));
vi.mock("@/components/AgreementIndexCharts", () => {
  const dump = (name: string) => (props: Record<string, unknown>) => (
    <pre data-testid={name}>{JSON.stringify(props, null, 1)}</pre>
  );
  return {
    ProcessingStatusChart: dump("processing-status-chart"),
    DealTypesChart: dump("deal-types-chart"),
  };
});

import { AgreementIndexOverview } from "./AgreementIndexOverview";

const statusData: AgreementStatusSummaryResponse = {
  latest_filing_date: "2022-12-31",
  metadata_covered_agreements: 1234,
  metadata_coverage_pct: 87.654,
  metadata_field_coverage: [
    {
      field: "transaction_price_cash",
      label: "Cash price",
      ingested_eligible_agreements: 2000,
      ingested_covered_agreements: 1500,
      ingested_coverage_pct: 75,
      processed_eligible_agreements: 1000,
      processed_covered_agreements: 999,
      processed_coverage_pct: 99.95,
      note: "Cash or mixed deals only.",
    },
    {
      field: "target",
      label: "Target",
      ingested_eligible_agreements: 3000,
      ingested_covered_agreements: 0,
      ingested_coverage_pct: null,
      processed_eligible_agreements: 0,
      processed_covered_agreements: 0,
      processed_coverage_pct: null,
      note: null,
    },
  ],
  taxonomy_covered_sections: 456789,
  taxonomy_coverage_pct: null,
  years: [
    { year: 2019, color: "green", current_stage: "4_done", count: 1000 },
    { year: 2019, color: "yellow", current_stage: "0_staging", count: 12 },
    { year: 2019, color: "red", current_stage: "3_xml", count: 30 },
    { year: 2020, color: "green", current_stage: "4_done", count: 1500 },
    { year: 2020, color: "gray", current_stage: "0_staging", count: 7 },
    { year: 2020, color: "red", current_stage: "2_tagging", count: 3 },
    { year: 2021, color: "yellow", current_stage: "1_pre_processing", count: 40 },
    { year: 2021, color: "red", current_stage: "3_xml", count: 25 },
    { year: 2021, color: "red", current_stage: "unknown_stage", count: 9 },
    { year: 2022, color: "green", current_stage: "4_done", count: 2222 },
    { year: 2022, color: "yellow", current_stage: "2_tagging", count: -5 },
    { year: 2022, color: "yellow", current_stage: "3_xml", count: 0 },
  ],
};

const dealTypeData: AgreementDealTypeSummaryResponse = {
  years: [
    { year: 2020, deal_type: "merger", count: 800 },
    { year: 2020, deal_type: "asset_acquisition", count: 50 },
    { year: 2020, deal_type: "zeta_type", count: 3 },
    { year: 2021, deal_type: "merger", count: 900 },
    { year: 2021, deal_type: " ", count: 4 },
    { year: 2021, deal_type: "alpha_type", count: 2 },
    { year: 2021, deal_type: "tender_offer", count: 20 },
    { year: 2022, deal_type: "merger", count: 100 },
    { year: 2022, deal_type: "merger", count: 5 },
    { year: 2022, deal_type: "unknown", count: 1 },
  ],
} as AgreementDealTypeSummaryResponse;

/** One tag per line keeps the snapshot small and its diffs readable. */
function markupLines(container: HTMLElement): string {
  return container.innerHTML.replace(/></g, ">\n<");
}

function queryState<T>(data: T | null) {
  return {
    data,
    isLoading: false,
    isLoaded: true,
    error: null,
    apiError: null,
    refetch: vi.fn(),
  };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  statusSummary.mockReset();
  dealTypesSummary.mockReset();
});

describe("AgreementIndexOverview markup", () => {
  it("renders the same markup for data that spans the 2020/2021 source split", async () => {
    statusSummary.mockReturnValue(queryState(statusData));
    dealTypesSummary.mockReturnValue(queryState(dealTypeData));
    const { container } = render(<AgreementIndexOverview />);
    await screen.findAllByTestId("processing-status-chart");
    await screen.findAllByTestId("deal-types-chart");
    const terms = container.querySelectorAll("dl[aria-label='Staging'] dt");
    expect(Array.from(terms, (term) => term.textContent)).toEqual(["Staged", "Awaiting validation"]);
    for (const term of terms) {
      expect(term.nextElementSibling?.tagName).toBe("DD");
    }
    expect(markupLines(container)).toMatchSnapshot();
  });

  it("renders the same markup for data after the split with empty coverage", async () => {
    statusSummary.mockReturnValue(
      queryState({
        ...statusData,
        metadata_coverage_pct: null,
        metadata_field_coverage: [],
        taxonomy_coverage_pct: 12.25,
        years: statusData.years.filter((row) => row.year >= 2021),
      }),
    );
    dealTypesSummary.mockReturnValue(
      queryState({
        years: dealTypeData.years.filter((row) => row.year >= 2021),
      } as AgreementDealTypeSummaryResponse),
    );
    const { container } = render(<AgreementIndexOverview />);
    await screen.findAllByTestId("processing-status-chart");
    await screen.findAllByTestId("deal-types-chart");
    expect(markupLines(container)).toMatchSnapshot();
  });

  it("drops the old deal-type table when live coverage changes before scrolling", async () => {
    vi.stubGlobal("IntersectionObserver", class {
      observe() {}
      disconnect() {}
    });
    const pending = { ...queryState(null), isLoading: true, isLoaded: false };
    statusSummary.mockReturnValue(pending);
    dealTypesSummary.mockReturnValue({ ...pending, isLoading: false });
    const initialDealTypes = { years: [{ year: 2022, deal_type: "merger", count: 4722 }] };
    const props = { initialStatus: statusData, initialDealTypes };
    const { rerender } = render(<AgreementIndexOverview {...props} />);
    await screen.findByTestId("deal-types-chart");
    statusSummary.mockReturnValue(queryState(statusData));
    rerender(<AgreementIndexOverview {...props} />);
    expect(screen.getByTestId("deal-types-chart")).toBeTruthy();
    expect(dealTypesSummary).toHaveBeenLastCalledWith({ enabled: false });
    statusSummary.mockReturnValue(queryState({ ...statusData, latest_filing_date: "2023-01-01" }));
    rerender(<AgreementIndexOverview {...props} />);
    expect(dealTypesSummary).toHaveBeenLastCalledWith({ enabled: true });
    expect(screen.queryByTestId("deal-types-chart")).toBeNull();
    expect(screen.getByText("Loading deal types…")).toBeTruthy();
    dealTypesSummary.mockReturnValue(queryState(dealTypeData));
    rerender(<AgreementIndexOverview {...props} />);
    await screen.findByTestId("deal-types-chart");
  });

  it("announces pending charts without reporting zero counts", () => {
    const pending = { ...queryState(null), isLoading: true, isLoaded: false };
    statusSummary.mockReturnValue(pending);
    dealTypesSummary.mockReturnValue(pending);
    const { container } = render(<AgreementIndexOverview />);
    expect(screen.getByText("Loading processing status…")).toBeTruthy();
    expect(screen.getByText("Loading deal types…")).toBeTruthy();
    expect(container.querySelector("dd, td")).toBeNull();
  });
});
