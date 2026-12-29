// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Link, MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import textJson from "@/data/sample-agreement-text.json";
import {
  parseFilingParagraph,
  quoteRanges,
  sample,
  sampleMatches,
  type SectionText,
  splitAtRanges,
  splitReferences,
} from "@/lib/sample-agreement";
import SampleAgreement from "./SampleAgreement";

const sectionTexts = textJson as unknown as Record<string, SectionText>;

function renderSample() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <SampleAgreement />
        <Link to="/#sample">Back to the sample</Link>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

const respond = () => vi.fn(async () => new Response(JSON.stringify(sectionTexts)));
const sheet = () => document.querySelector(".sample-sheet")!.textContent;
const marks = () => Array.from(document.querySelectorAll(".sample-sheet mark"), (mark) => mark.textContent).join("");
const chooseFormat = (name: string) => fireEvent.click(screen.getByRole("radio", { name }));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("sample agreement data", () => {
  it("holds every section in both files, with the opening text identical", () => {
    expect(sample.sections.map((section) => section.number)).toEqual(Object.keys(sectionTexts));
    const { attributes, children } = sectionTexts[sample.opening];
    expect(sample.openingText).toEqual({ attributes, children });
    for (const section of sample.sections) {
      expect(Object.fromEntries(sectionTexts[section.number].attributes).uuid).toBe(section.uuid);
      expect(section.topics.some((topic) => topic.id === section.firstTopic)).toBe(true);
    }
  });

  it.each(sample.sections.map((section) => [section.number, section] as const))(
    "finds every topic quote of section %s in the text and in the filing",
    (number, section) => {
      const { attributes, children, filing } = sectionTexts[number];
      const paragraphs = children.filter(([tag]) => tag === "text").map(([, text]) => text);
      const filed = filing.filter((html) => html !== null).map((html) => parseFilingParagraph(html).text);
      const ids = JSON.parse(Object.fromEntries(attributes).standardId) as string[];
      for (const topic of section.topics) {
        expect(ids).toContain(topic.id);
        for (const quote of topic.quotes) {
          expect(paragraphs.some((text) => text.includes(quote)), `${topic.id} in the text`).toBe(true);
          expect(filed.some((text) => text.includes(quote)), `${topic.id} in the filing`).toBe(true);
        }
      }
    },
  );
});

describe("sample text helpers", () => {
  it("splits text at quotes and keeps offsets across elements", () => {
    const ranges = quoteRanges("one two three", ["two three", "missing"]);
    expect(ranges).toEqual([[4, 13]]);
    expect(splitAtRanges("one two", ranges)).toEqual([
      { text: "one ", marked: false },
      { text: "two", marked: true },
    ]);
    expect(splitAtRanges(" three", ranges, 7)).toEqual([{ text: " three", marked: true }]);
  });

  it("links known sections only and loses no text", () => {
    const text = "See Section 7.1(b), Section 99.9 and Section 7.3.";
    const parts = splitReferences(text);
    expect(parts.map((part) => part.text).join("")).toBe(text);
    expect(parts.filter((part) => part.sectionUuid).map((part) => part.text)).toEqual(["Section 7.1(b)", "Section 7.3"]);
  });

  it("keeps words and emphasis from the filing but none of its markup", () => {
    const parsed = parseFilingParagraph(
      '<p align="center" style="margin-top:12pt" onclick="x()">A <u>Section</u><u></u><u> 7.1</u>\n<b><i>Fee</i></b><img src="x"></p>',
    );
    expect(parsed.text).toBe("A Section 7.1 Fee");
    expect(parsed.centered).toBe(true);
    expect(parsed.marginTop).toBe("12pt");
    expect(parsed.runs.at(-1)).toEqual({ text: "Fee", offset: 14, bold: true, italic: true, underline: false });
  });
});

describe("SampleAgreement", () => {
  it("shows the opening section and its quote without a request", () => {
    const fetch = respond();
    vi.stubGlobal("fetch", fetch);
    renderSample();
    expect(screen.getByRole("heading", { level: 3 }).textContent).toBe("§7.3 Expenses and Termination Fees");
    expect(marks()).toContain("$1,000,000,000");
    expect(screen.getByRole("button", { name: "Target Termination Fee", pressed: true })).toBeTruthy();
    const link = screen.getByRole("link", { name: "Open in the reader" }).getAttribute("href");
    expect(link).toContain(`/agreements/${sample.agreementUuid}?`);
    expect(new URL(link!, "https://pandects.org").searchParams.get("from")).toBe("/#sample");
    expect(fetch).not.toHaveBeenCalled();
  });

  it("marks another topic's quote and links to its agreements", () => {
    vi.stubGlobal("fetch", respond());
    renderSample();
    fireEvent.click(screen.getByRole("button", { name: "Reverse Termination Fee" }));
    expect(marks()).toContain("$1,478,000,000");
    expect(marks()).not.toContain("$1,000,000,000");
    expect(screen.getByRole("link", { name: /agreements with this topic/i }).getAttribute("href"))
      .toBe("/search?standard_id=ma.termination.fee.reverse");
  });

  it("shows the same quote in the XML and on the SEC page", async () => {
    vi.stubGlobal("fetch", respond());
    renderSample();
    chooseFormat("XML");
    expect(marks()).toContain('"ma.termination.fee.target"');
    expect(marks()).toContain("$1,000,000,000");
    chooseFormat("SEC page");
    expect(await screen.findByText("91")).toBeTruthy();
    expect(marks()).toContain("$1,000,000,000");
    chooseFormat("SEC HTML");
    expect(screen.getByRole("region", { name: "Section 7.3, SEC HTML" }).textContent).toContain("<u>Section</u><u></u><u>\u00a07.1(g)</u>");
    // The HTML cannot mark a quote, so choosing a topic returns to the page.
    fireEvent.click(screen.getByRole("button", { name: "Fees and Expenses" }));
    expect(screen.getByRole("radio", { name: "SEC page", checked: true })).toBeTruthy();
  });

  it("steps through the sections in both directions, by button and arrow key", async () => {
    vi.stubGlobal("fetch", respond());
    renderSample();
    const heading = () => screen.getByRole("heading", { level: 3 }).textContent;
    const next = screen.getByRole("button", { name: "Next section" });
    fireEvent.click(next);
    expect(heading()).toContain("§8.9");
    await waitFor(() => expect(sheet()).toContain("laws of the State of Delaware"));
    fireEvent.keyDown(next, { key: "ArrowRight" });
    expect(heading()).toContain("§1.8");
    fireEvent.keyDown(screen.getByRole("region", { name: "Section 1.8, Text" }), { key: "ArrowLeft" });
    expect(heading()).toContain("§8.9");
    // A held key and a key pressed on a link in the text do nothing.
    fireEvent.keyDown(next, { key: "ArrowRight", repeat: true });
    fireEvent.click(screen.getByRole("button", { name: "Previous section" }));
    fireEvent.keyDown(screen.getAllByRole("link", { name: "Section 7.3" })[0], { key: "ArrowRight" });
    expect(heading()).toContain("§7.3");
    fireEvent.click(next);
    // Arrow keys inside the format control move between formats, not sections.
    fireEvent.keyDown(screen.getByRole("radio", { name: "Text" }), { key: "ArrowRight" });
    expect(heading()).toContain("§8.9");
  });

  it("offers a retry when the text cannot load", async () => {
    const fetch = vi.fn()
      .mockResolvedValueOnce(new Response("", { status: 503 }))
      .mockResolvedValueOnce(new Response(JSON.stringify(sectionTexts)));
    vi.stubGlobal("fetch", fetch);
    renderSample();
    fireEvent.click(screen.getByRole("button", { name: "Next section" }));
    fireEvent.click(await screen.findByRole("button", { name: "Try again" }));
    expect(document.activeElement).toBe(screen.getByRole("region", { name: "Section 8.9, Text" }));
    await waitFor(() => expect(sheet()).toContain("laws of the State of Delaware"));
  });

  it("leaves the scroll positions alone until a visitor acts", () => {
    vi.stubGlobal("fetch", respond());
    const scrollIntoView = vi.fn();
    const scrollTop = vi.spyOn(Element.prototype, "scrollTop", "set");
    Element.prototype.scrollIntoView = scrollIntoView;
    renderSample();
    expect(scrollTop).not.toHaveBeenCalled();
    expect(scrollIntoView).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("link", { name: "Back to the sample" }));
    expect(scrollIntoView).toHaveBeenCalledOnce();
    expect(document.activeElement).toBe(document.getElementById("sample"));
    scrollTop.mockRestore();
  });

  it("switches the request and keeps the results in view", () => {
    vi.stubGlobal("fetch", respond());
    renderSample();
    expect(screen.getByRole("tabpanel").textContent).toContain("Use Pandects to find");
    fireEvent.mouseDown(screen.getByRole("tab", { name: /Query the database/ }), { button: 0 });
    expect(screen.getByRole("tabpanel").textContent).toContain("ORDER BY transaction_price_total DESC");
    const table = within(screen.getByRole("table"));
    expect(table.getAllByRole("row")).toHaveLength(6);
    for (const match of sampleMatches) {
      expect(table.getByRole("rowheader", { name: match.target })).toBeTruthy();
      expect(table.getByRole("cell", { name: `§${match.section}` })).toBeTruthy();
    }
  });
});
