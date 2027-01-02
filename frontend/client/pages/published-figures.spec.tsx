// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ComponentType } from "react";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import About from "./About";
import AgreementIndex from "./AgreementIndex";
import Landing from "./Landing";
import Leaderboards from "./Leaderboards";
import TrendsAnalyses from "./TrendsAnalyses";

// The figures built into the pages belong to the public API only.
vi.mock("@/lib/api-config", async (original) => ({
  ...(await original<typeof import("@/lib/api-config")>()),
  API_BASE_URL: "https://api.pandects.org",
}));

function open(Page: ComponentType) {
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter><main tabIndex={-1}><Page /></main></MemoryRouter>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  // The deal types load as their panel comes near.
  vi.stubGlobal("IntersectionObserver", class {
    constructor(private seen: IntersectionObserverCallback) {}
    observe(target: Element) { this.seen([{ isIntersecting: true, target }] as IntersectionObserverEntry[], this as never); }
    disconnect() {}
  });
  window.matchMedia = ((media: string) => ({
    matches: false, media, addEventListener() {}, removeEventListener() {},
  })) as never;
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

// Google keeps a page that shows only an error out of search results.
it.each([
  ["Agreement index", AgreementIndex, 3],
  ["Leaderboards", Leaderboards, 1],
  ["Trends & analyses", TrendsAnalyses, 1],
] as const)("%s keeps the published figures when the API does not answer", async (_name, Page, notes) => {
  open(Page);
  await vi.waitFor(() => expect(screen.getAllByText(/The latest (figures|totals) did not load/)).toHaveLength(notes));
  expect(screen.queryByRole("alert")).toBeNull();
  expect(document.querySelectorAll("tbody tr").length).toBeGreaterThan(20);
  expect(document.body.textContent).toMatch(/These are from the \w+ \d+, 2\d{3} release/);
});

it("keeps the totals of the About page", async () => {
  open(About);
  await screen.findByText(/The latest figures did not load/);
  expect(screen.queryByText("Unavailable")).toBeNull();
});

// jsdom lays nothing out: these classes keep About inside a 360 px screen with doubled text.
it("lets the About heading and figures wrap", () => {
  open(About);
  expect(screen.getByRole("heading", { level: 1 }).className).toContain("wrap-anywhere");
  const term = screen.getByText("Agreements", { selector: "dt", exact: false });
  expect(term.className).toContain("min-w-0");
  expect(term.parentElement?.className).toContain("flex-wrap");
});

// With doubled text, the button must drop under the title before it splits "Agreement".
it("lets the Agreement index button wrap under its title", () => {
  open(AgreementIndex);
  const title = screen.getByRole("heading", { level: 1 }).parentElement;
  expect(title?.className).toContain("sm:basis-48");
  expect(title?.parentElement?.className).toContain("sm:flex-wrap");
});

it("keeps the chart control, and repeats every failed request with one press", async () => {
  open(AgreementIndex);
  await vi.waitFor(() => expect(screen.getAllByText(/The latest (figures|totals) did not load/)).toHaveLength(3));
  expect(screen.getByLabelText("Deal type chart mode")).toBeTruthy();
  const paths = () => vi.mocked(fetch).mock.calls.map(([url]) => new URL(String(url instanceof Request ? url.url : url)).pathname);
  const first = new Set(paths());
  vi.mocked(fetch).mockClear().mockReturnValue(new Promise(() => {}));
  const [button] = screen.getAllByRole("button", { name: "Try again" });
  button.focus();
  fireEvent.click(button);
  await vi.waitFor(() => expect(new Set(paths())).toEqual(first));
  expect(first.size).toBe(3);
  // The button goes away, and the keyboard keeps its place.
  await vi.waitFor(() => expect(document.activeElement).toBe(screen.getByRole("main")));
});

it("keeps the figures of the front page, with one note and one button for all failed requests", async () => {
  open(Landing);
  await vi.waitFor(() => expect(screen.getAllByText(/The latest figures did not load. These are from the \w+ \d+, 2\d{3} release/)).toHaveLength(1));
  const paths = () => vi.mocked(fetch).mock.calls.map(([url]) => new URL(String(url instanceof Request ? url.url : url)).pathname);
  const all = new Set(["/v1/agreements-deal-types-summary", "/v1/changelog", "/v1/dumps"]);
  await vi.waitFor(() => expect(new Set(paths())).toEqual(all));
  await vi.waitFor(() => expect(screen.queryByText(/Loading/)).toBeNull());
  expect(screen.queryByText(/unavailable/i)).toBeNull();
  expect(screen.getByRole("heading", { level: 1 }).textContent).toMatch(/^\d+,\d{3} M&A agreements$/);
  expect(screen.getByRole("slider", { name: "Agreements filed through year" })).toBeTruthy();
  expect(within(screen.getByRole("table", { name: "Bulk releases" })).getAllByRole("row")).toHaveLength(4);
  expect(screen.getByText(/\d (GB|MB)/)).toBeTruthy();
  vi.mocked(fetch).mockClear().mockReturnValue(new Promise(() => {}));
  fireEvent.click(screen.getByRole("button", { name: "Try again" }));
  await vi.waitFor(() => expect(new Set(paths())).toEqual(all));
});

const side = { top_by_count: [], top_by_value: [], annual: [] };
const ownership = { mix_by_year: [], deal_size_by_year: [], buyer_type_matrix: [] };
it.each<[string, ComponentType, unknown]>([
  ["counsel-leaderboards without annual", Leaderboards, { buy_side: { ...side, annual: undefined }, sell_side: side }],
  ["agreement-trends without industries", TrendsAnalyses, { ownership }],
  ["deal types and changelog without their lists", Landing, {}],
  ["agreements-summary without its numbers", About, {}],
])("shows the built-in figures after an incomplete answer: %s", async (_name, Page, answer) => {
  vi.mocked(fetch).mockImplementation(async () => Response.json(answer));
  open(Page);
  expect(await screen.findByText(/did not load. These are from/)).toBeTruthy();
  expect(screen.queryByText("Unavailable")).toBeNull();
  expect(screen.getByRole("heading", { level: 1 })).toBeTruthy();
  expect(document.body.textContent).toMatch(/\d,\d{3}/);
  const calls = vi.mocked(fetch).mock.calls.length;
  fireEvent.click(screen.getByRole("button", { name: "Try again" }));
  await vi.waitFor(() => expect(vi.mocked(fetch).mock.calls.length).toBeGreaterThan(calls));
});

it.each<[string, ComponentType]>([
  ["Leaderboards", Leaderboards],
  ["Trends & analyses", TrendsAnalyses],
  ["About", About],
  ["The front page", Landing],
  ["Agreement index", AgreementIndex],
])("%s dates the built-in figures while the API is slow, without a move of the page", async (_name, Page) => {
  const answers: ((response: Response) => void)[] = [];
  vi.mocked(fetch).mockImplementation(() => new Promise((resolve) => { answers.push(resolve); }));
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  try {
    open(Page);
    act(() => { vi.advanceTimersByTime(1_000); });
    expect(screen.queryByText(/still loading/)).toBeNull();
    act(() => { vi.advanceTimersByTime(1_500); });
  } finally {
    vi.useRealTimers();
  }
  const line = screen.getByText(/^The latest figures are still loading. These are from the \w+ \d+, 2\d{3} release.$/);
  // It lies over the page, not in it.
  expect(line.parentElement).toBe(document.body);
  expect(line.className).toContain("fixed");
  expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
  const answer = {
    agreements: 3, processed_agreements: 2, sections: 1, pages: 1, years: [], releases: [],
    buy_side: side, sell_side: side, ownership, industries: { target_industries_by_year: [], pairings: [] },
  };
  for (const send of answers) send(Response.json(answer));
  await vi.waitFor(() => expect(screen.queryByText(/still loading/)).toBeNull());
});

it.each([
  ["an empty answer", async () => Response.json({})],
  ["a server error", async () => Response.json({ error: "down" }, { status: 500 })],
])("shows the same built-in Agreement index after %s", async (_name, answer) => {
  vi.mocked(fetch).mockImplementation(answer);
  open(AgreementIndex);
  await vi.waitFor(() => expect(screen.getAllByText(/The latest (figures|totals) did not load/)).toHaveLength(3));
  expect(screen.queryByText("Something went wrong")).toBeNull();
  expect(within(screen.getByRole("region", { name: "Dataset totals" })).queryByText("—")).toBeNull();
  expect(screen.getByLabelText("Deal type chart mode")).toBeTruthy();
});

const LANDING_CALLS = {
  "agreements-deal-types-summary": ["agreement counts", "These are", { years: [{ year: 2026, deal_type: "merger", count: 5 }] }],
  dumps: ["download size", "This is", [{ timestamp: "latest", sql: "https://bulk.pandects.org/dumps/latest.sql.gz", size_bytes: 5e9 }]],
  changelog: ["release list", "This is", { releases: [{ version: "2027-01-02", dump_key: "dumps/x.sql.gz", dump_sha256: "x", stats: {} }] }],
} as const;
type LandingCall = keyof typeof LANDING_CALLS;
const landingCall = (request: RequestInfo | URL) =>
  new URL(String(request instanceof Request ? request.url : request)).pathname.split("/").pop() as LandingCall;

it.each(Object.keys(LANDING_CALLS) as LandingCall[])("names only the old part of the front page when %s fails alone", async (failed) => {
  vi.mocked(fetch).mockImplementation(async (request) => {
    const call = landingCall(request);
    if (call === failed) throw new TypeError("Failed to fetch");
    return Response.json(LANDING_CALLS[call][2]);
  });
  open(Landing);
  const [part, these] = LANDING_CALLS[failed];
  expect(await screen.findByText(new RegExp(`^The latest ${part} did not load. ${these} from the \\w+ \\d+, 2\\d{3} release.$`))).toBeTruthy();
  expect(screen.getAllByText(/did not load/)).toHaveLength(1);
  expect(screen.getAllByRole("button", { name: "Try again" })).toHaveLength(1);
});

it("names a failed part of the front page apart from one that is still loading", async () => {
  vi.mocked(fetch).mockImplementation(async (request) => {
    const call = landingCall(request);
    if (call === "changelog") return new Promise(() => {});
    if (call === "dumps") return Response.json(LANDING_CALLS.dumps[2]);
    throw new TypeError("Failed to fetch");
  });
  open(Landing);
  expect(await screen.findByText(/^The latest agreement counts did not load. These are/)).toBeTruthy();
  expect(await screen.findByText(/^The latest release list is still loading. This is/, undefined, { timeout: 4_000 })).toBeTruthy();
});
