// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { apiGet } from "@/lib/api/client";

vi.mock("@/lib/api/client", async (original) => ({
  ...(await original<typeof import("@/lib/api/client")>()),
  apiGet: vi.fn(),
}));

const page = {
  agreement_uuid: "a1", target: "Acme, Inc.", acquirer: "Bolt Corp.", filing_date: "2023-09-21", deal_type: "merger",
  counsel: { target: ["Firm A"], acquirer: [] }, related: [],
};
const year = { years: [{ year: 2023, count: 1 }], year: 2023, results: [page] };
const retry = vi.fn();
const SERVED = '<div data-path="/agreements/a1"><h1>Served deal</h1><section class="agreement-about">Served facts</section></div>';

/** The module reads the page once, as a browser does when it loads the code. */
async function show(path: string, served = "") {
  document.body.innerHTML = served && `<div id="served-page">${served}</div>`;
  vi.resetModules();
  const [{ AboutAgreement }, { ReaderSkeleton, ServedAgreement }, { default: AgreementYear }] = await Promise.all([
    import("./AboutAgreement"), import("./ReaderSkeleton"), import("@/pages/AgreementYear"),
  ]);
  const Where = () => <output>{useLocation().pathname}</output>;
  const id = path.split("/").at(-1)!;
  await act(async () => {
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter initialEntries={[path]}>
          <Where />
          <Routes>
            <Route path="/agreements/year/:year" element={<AgreementYear />} />
            <Route path="/failed/:id" element={<ServedAgreement html={SERVED} placeRef={{ current: null }} onRetry={retry} />} />
            <Route path="*" element={<><ReaderSkeleton agreementUuid={id} placeRef={{ current: null }} /><AboutAgreement agreementUuid={id} /></>} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
      { container: document.body.appendChild(document.createElement("div")) },
    );
  });
}

beforeEach(() => {
  vi.mocked(apiGet).mockReset().mockImplementation(async (_path, params) => (params ? year : page));
});
afterEach(cleanup);

it("keeps the served page until the reader is ready, and its facts after that", async () => {
  await show("/agreements/a1", SERVED);
  expect(screen.getAllByText("Served facts").length).toBeGreaterThan(1);
  expect(screen.queryByRole("status", { name: "" })?.textContent ?? "").not.toContain("Loading agreement");
  expect(apiGet).not.toHaveBeenCalled();
});

it("keeps the served page under the note when the agreement does not load", async () => {
  await show("/failed/a1", SERVED);
  expect(screen.getByText("The full text did not load.").closest("[data-nosnippet]")).toBeTruthy();
  expect(screen.getAllByText("Served facts").length).toBeGreaterThan(1);
  fireEvent.click(screen.getByRole("button", { name: "Try again" }));
  expect(retry).toHaveBeenCalledOnce();
});

it("loads the facts of another agreement and follows its links in the app", async () => {
  await show("/agreements/b2", SERVED);
  expect(screen.getByText("Loading agreement")).toBeTruthy();
  expect(apiGet).toHaveBeenCalledWith("v1/agreement-pages/b2", undefined, expect.anything());
  expect(await screen.findByText("Firm A")).toBeTruthy();
  fireEvent.click(screen.getByRole("link", { name: "Agreements filed in 2023" }), { metaKey: true });
  expect(screen.getByText("/agreements/b2")).toBeTruthy();
  await act(async () => void fireEvent.click(screen.getByRole("link", { name: "Agreements filed in 2023" })));
  expect(screen.getByText("/agreements/year/2023")).toBeTruthy();
  expect(await screen.findByRole("link", { name: "Acme, Inc. / Bolt Corp." })).toBeTruthy();
  await vi.waitFor(() => expect(document.title).toBe("M&A agreements filed in 2023 | Pandects"));
});

it("shows the reader without the facts when they cannot load", async () => {
  vi.mocked(apiGet).mockRejectedValue(new Error("down"));
  await show("/agreements/b2");
  expect(screen.queryByText("About this agreement")).toBeNull();
});

it("says when a year cannot load", async () => {
  vi.mocked(apiGet).mockRejectedValue(new Error("down"));
  await show("/agreements/year/2023");
  expect(await screen.findByRole("button", { name: /try again|retry/i })).toBeTruthy();
});
