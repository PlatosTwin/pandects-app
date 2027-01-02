// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import exampleSources from "@/data/example-agreement-sources.json";
import example from "@/data/example-agreement.json";
import { publisher, sourcesFor, type DealSource } from "@/lib/deal-sources";
import { SourcedValue } from "./SourcedValue";

const release: DealSource = {
  field: "transaction_price_cash",
  url: "https://newsroom.example.com/deal",
  published_at: "2023-09-21",
  quote: "approximately $28 billion in equity value",
};
const filing: DealSource = {
  field: "transaction_consideration",
  url: "https://www.sec.gov/Archives/deal.htm",
  published_at: null,
  quote: null,
};

// The first load of the card can take longer than a query waits.
beforeAll(async () => { await import("./SourceCard"); });
beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

const price = () => render(<SourcedValue label="Price" sources={[release, filing]}>$28.0 billion</SourcedValue>);

describe("deal sources", () => {
  it("leaves a value without sources as plain text", () => {
    const { container } = render(<SourcedValue label="Target" sources={[]}>Splunk Inc.</SourcedValue>);
    expect(container.innerHTML).toBe("Splunk Inc.");
  });

  it("opens from the value, names each link and returns focus on Escape", async () => {
    price();
    const value = screen.getByRole("button", { name: "$28.0 billion, show sources" });
    value.focus();
    fireEvent.click(value);
    const card = await screen.findByRole("dialog", { name: "Price sources" });
    await waitFor(() => expect(document.activeElement).toBe(card));
    expect(value.getAttribute("aria-expanded")).toBe("true");
    const [first, second] = within(card).getAllByRole("link");
    expect([first.getAttribute("href"), first.textContent]).toEqual([
      release.url, "newsroom.example.com (opens in a new tab)",
    ]);
    expect(second.textContent).toMatch(/^SEC filing/);
    expect(card.textContent).toContain("approximately $28 billion in equity value");
    expect(card.textContent).toContain("Sep 21, 2023");
    fireEvent.keyDown(card, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(document.activeElement).toBe(value);
  });

  it("opens on hover without taking focus, and stays open on the way to the card", async () => {
    price();
    const value = screen.getByRole("button", { name: /28\.0 billion/ });
    const point = (type: "pointerover" | "pointerout", element: Element, pointerType = "mouse") => {
      const event = new MouseEvent(type, { bubbles: true });
      Object.defineProperty(event, "pointerType", { value: pointerType });
      fireEvent(element, event);
    };
    point("pointerover", value, "touch");
    await act(() => new Promise((done) => setTimeout(done, 200)));
    expect(screen.queryByRole("dialog")).toBeNull();
    point("pointerout", value, "touch");

    point("pointerover", value);
    const card = await screen.findByRole("dialog", { name: "Price sources" });
    expect(document.activeElement).toBe(document.body);
    point("pointerout", value);
    point("pointerover", card);
    await act(() => new Promise((done) => setTimeout(done, 300)));
    expect(screen.queryByRole("dialog")).not.toBeNull();
    point("pointerout", card);
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("shows one card at a time, and gives focus back to the value whose card it closes", async () => {
    render(
      <>
        <SourcedValue label="Price" sources={[release]}>$28.0 billion</SourcedValue>
        <SourcedValue label="Consideration" sources={[filing]}>All cash</SourcedValue>
      </>,
    );
    const value = screen.getByRole("button", { name: /28\.0 billion/ });
    fireEvent.click(value);
    const card = await screen.findByRole("dialog", { name: "Price sources" });
    await waitFor(() => expect(document.activeElement).toBe(card));
    const hover = new MouseEvent("pointerover", { bubbles: true });
    Object.defineProperty(hover, "pointerType", { value: "mouse" });
    fireEvent(screen.getByRole("button", { name: /All cash/ }), hover);
    await screen.findByRole("dialog", { name: "Consideration sources" });
    await waitFor(() => expect(screen.getAllByRole("dialog")).toHaveLength(1));
    expect(document.activeElement).toBe(value);
  });

  it("does not open while a button is held, as when selecting text", async () => {
    price();
    const drag = new MouseEvent("pointerover", { bubbles: true, buttons: 1 });
    Object.defineProperty(drag, "pointerType", { value: "mouse" });
    fireEvent(screen.getByRole("button", { name: /28\.0 billion/ }), drag);
    await act(() => new Promise((done) => setTimeout(done, 200)));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("names the part of a price that a source supports", async () => {
    render(<SourcedValue label="Value" sources={[{ ...release, part: "Cash" }]}>$28B</SourcedValue>);
    fireEvent.click(screen.getByRole("button", { name: /28B/ }));
    expect((await screen.findByRole("dialog")).querySelector("p")?.textContent).toMatch(/^Cash/);
  });

  it("leaves out a source with a malformed link, and keeps the others", () => {
    const broken = { ...release, url: "https://6-9-14.11:09am.example.com/x" };
    expect(sourcesFor([broken, release], [release.field])).toEqual([release]);
  });

  it("leaves out a link without a quote when another source quotes the page", () => {
    const bare = { ...release, quote: null };
    expect(sourcesFor([bare, release, filing], [release.field, filing.field])).toEqual([release, filing]);
    expect(sourcesFor([bare], [release.field])).toEqual([bare]);
  });

  it("orders sources by field and drops a source that two fields share", () => {
    const shared = { ...release, field: "transaction_price_total" };
    expect(sourcesFor([filing, release, shared], ["transaction_price_total", "transaction_price_cash", "transaction_consideration"]))
      .toEqual([shared, filing]);
    expect(sourcesFor(undefined, ["purpose"])).toEqual([]);
  });

  it("names a publisher from the link", () => {
    expect(publisher("https://www.sec.gov/x")).toBe("SEC filing");
    expect(publisher("https://www.nexttv.com/news/x")).toBe("nexttv.com");
  });
});

describe("example deal sources", () => {
  it("quote the deal on the page", () => {
    expect(example.agreementUuid).toBe("0fda38e0-7c88-50ad-ae06-b69ce29d868e");
    const quotes = (field: string) => sourcesFor(exampleSources, [field]).map(({ quote }) => quote).join(" ");
    expect(quotes("transaction_price_cash")).toContain("$28 billion");
    expect(quotes("transaction_consideration")).toContain("cash per share");
    expect(quotes("target_type")).toContain("NASDAQ: SPLK");
    expect(quotes("announce_date")).toContain("September 21, 2023");
    expect(quotes("close_date")).toContain("March 18, 2024");
  });
});
