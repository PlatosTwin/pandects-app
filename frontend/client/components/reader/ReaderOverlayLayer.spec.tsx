// @vitest-environment jsdom
import { useRef } from "react";
import { MemoryRouter } from "react-router-dom";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { ReaderOverlayLayer } from "./ReaderOverlayLayer";
import {
  buildReaderOverlay,
  collectTextAnchors,
  type ReaderIndex,
  type ReaderOutlineNode,
  type ReaderOverlay,
  type ReaderXref,
} from "@/lib/reader-index";
import { parseXMLContent } from "@/lib/xml-parser";

afterEach(cleanup);

const LINK_TEXT = "the cited place";

function overlayFor(target: ReaderOutlineNode, xref: Partial<ReaderXref>) {
  return buildReaderOverlay(
    {
      schema: 1,
      enricher: "test",
      agreement_uuid: "doc",
      xml_version: 1,
      stats: {},
      outline: [target],
      terms: [],
      uses: {},
      xrefs: [
        {
          at: { s: "s9", t: 0 },
          span: [0, 11],
          text: "Section 8.15",
          status: "resolved",
          target: target.id,
          ...xref,
        },
      ],
    },
    collectTextAnchors(parseXMLContent("<document><body></body></document>")),
  );
}

/** An agreement whose first paragraph defines the term "Tax Return". */
function definitionOverlay(first: string, second: string) {
  const index = {
    ...overlayFor(section(), {}).index,
    terms: [{ id: 7, term: "Tax Return", confidence: "high", decls: [{ anchor: { s: "u", t: 0 }, span: [1, 11], kind: "means", in: "Section 1.1" }] }],
  } as ReaderIndex;
  return buildReaderOverlay(index, collectTextAnchors(parseXMLContent(
    `<document><body><section uuid="u"><text>${first}</text><page>12</page><text>${second}</text></section></body></document>`,
  )));
}

function Harness({ target, xref = {}, overlay }: { target: ReaderOutlineNode; xref?: Partial<ReaderXref>; overlay?: ReaderOverlay }) {
  const containerRef = useRef<HTMLDivElement>(null);
  return (
    <MemoryRouter>
      <div ref={containerRef}>
        <a href="#target" data-xref-index="0">
          {LINK_TEXT}
        </a>
        <span data-term-id="7">Tax Return</span>
      </div>
      <ReaderOverlayLayer
        overlay={overlay ?? overlayFor(target, xref)}
        containerRef={containerRef}
        isMobile={false}
        onFollowXref={() => {}}
        onFollowOutline={() => {}}
        onGoToAnchor={() => {}}
        claimFocus={() => false}
      />
    </MemoryRouter>
  );
}

const section = (extra: Partial<ReaderOutlineNode> = {}): ReaderOutlineNode => ({
  id: "s8.15",
  kind: "section",
  label: "8.15",
  title: "Section 1.7 Parent Guarantor Guaranty.",
  anchor: { s: "u815" },
  ...extra,
});

function openCard() {
  act(() => {
    screen.getByText(LINK_TEXT).focus();
  });
}

describe("cross-reference card", () => {
  it("names the number the filing does not print", () => {
    render(<Harness target={section({ inferred: true })} />);
    openCard();
    expect(screen.getByText("Go to Section 8.15")).toBeTruthy();
    expect(
      screen.getByText(
        "The filed text does not print the number 8.15. It comes from the agreement's own references and section order.",
      ),
    ).toBeTruthy();
  });

  it("adds nothing for a printed number or a payload without the field", () => {
    render(<Harness target={section()} />);
    openCard();
    expect(screen.getByText("Go to Section 8.15")).toBeTruthy();
    expect(screen.queryByText(/does not print the number/)).toBeNull();
  });

  it("names a section target of a section fallback", () => {
    render(
      <Harness
        target={section({ id: "s6.4", label: "6.4", title: "Section 6.4 Covenants." })}
        xref={{ status: "section_fallback", text: "Section 6.4(e)(ii)" }}
      />,
    );
    openCard();
    expect(
      screen.getByText(
        "Section 6.4(e)(ii) was not found as its own subsection; this links to Section 6.4.",
      ),
    ).toBeTruthy();
  });

  it("names a paragraph target of a section fallback", () => {
    render(
      <Harness
        target={section({
          id: "s6.4(e)",
          kind: "sub",
          label: "6.4(e)",
          title: "(e) Each party shall",
          anchor: { s: "u64", t: 3 },
        })}
        xref={{ status: "section_fallback", text: "Section 6.4(e)(ii)" }}
      />,
    );
    openCard();
    expect(
      screen.getByText(
        "Section 6.4(e)(ii) was not found as its own subsection; this links to Section 6.4(e).",
      ),
    ).toBeTruthy();
  });

  it.each([
    ["x-exhibit-c", "C", "EXHIBIT C FORM OF VOTING AGREEMENT", "Exhibit C"],
    ["x-schedule-b-2", "B-2", "Schedule B-2", "Schedule B-2"],
    ["x-annex-1", "1", "Annex 1 to the Merger Agreement", "Annex 1"],
    // The title is blank when the text is hidden from a signed-out reader.
    ["x-appendix-a", "A", "", "Appendix A"],
  ])("names the kind of the attachment %s", (id, label, title, name) => {
    render(
      <Harness
        target={{ id, kind: "attachment", label, title, anchor: { s: "backMatter", t: 4 } }}
        xref={{ status: "section_fallback", text: `${name}-9` }}
      />,
    );
    openCard();
    expect(screen.getByRole("button", { name: `Go to ${name}` })).toBeTruthy();
    expect(
      screen.getByText(`${name}-9 was not found as its own subsection; this links to ${name}.`),
    ).toBeTruthy();
  });
});

describe("definition card", () => {
  const cardText = (first: string, second: string) => {
    render(<Harness target={section()} overlay={definitionOverlay(first, second)} />);
    fireEvent.click(screen.getByText("Tax Return"));
    return screen.getByText((_, element) => element?.tagName === "P" && element.textContent!.startsWith("“Tax Return” means")).textContent;
  };

  it.each([
    ["“Tax Return” means any return or", "report filed with a Tax authority."],
    ["“Tax Return” means any return filed with the Internal", "Revenue Service."],
    ["“Tax Return” means any return (including a report)", "that is filed."],
  ])("marks a definition that goes on after a page break: %s", (first, second) => {
    expect(cardText(first, second)).toBe(`${first}…`);
  });

  it.each([
    ["“Tax Return” means any return.", "Any other term is defined below."],
    ["“Tax Return” means any return. 2", "2 To be confirmed."],
    ["“Tax Return” means any return; and", "(b) any report."],
    ["“Tax Return” means any return", "“Taxes” means all taxes."],
    ["“Tax Return” means any of the following:", "a return;"],
  ])("adds nothing to a definition that is whole: %s", (first, second) => {
    expect(cardText(first, second)).toBe(first);
  });
});
