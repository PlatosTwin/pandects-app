// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { TableOfContents, extractTOCFromXML } from "@/components/TableOfContents";
import { ReaderContentsPanel } from "@/components/reader/ReaderContentsPanel";
import type { ReaderOutlineNode } from "@/lib/reader-index";

afterEach(cleanup);

const XML =
  '<document><body><article title="ARTICLE II EFFECT OF THE MERGER" uuid="a2">' +
  '<section title="Section 1.07 Effect of the Merger." uuid="s21"><text>[REDACTED]</text></section>' +
  "</article></body></document>";

const sub = (label: string, extra: Partial<ReaderOutlineNode> = {}): ReaderOutlineNode => ({
  id: `s${label}`,
  kind: "sub",
  label,
  title: "",
  anchor: { s: "s21", t: 1 },
  ...extra,
});

function renderWith(subs: ReaderOutlineNode[]) {
  render(
    <TableOfContents
      xmlContent={XML}
      activeItemId="s21"
      onSectionClick={() => {}}
      subsectionsFor={(uuid) => (uuid === "s21" ? subs : [])}
    />,
  );
}

describe("agreement contents", () => {
  it("keeps the section after a self-closing reserved section reachable and filterable", () => {
    const onSectionClick = vi.fn();
    const xmlContent = '<document><body><article uuid="a1" title="Article I">' +
      '<section title="1.1 Reserved" uuid="s1" />' +
      '<section uuid="s2" title="1.2 Termination"><text>Termination fee is due.</text></section>' +
      '<section uuid="s3" title="1.3 Reserved"></section></article></body></document>';
    const props = { xmlContent, targetSectionUuid: "s2", onSectionClick };
    const { rerender } = render(<TableOfContents {...props} />);
    const termination = screen.getByRole("button", { name: "Go to section: 1.2 Termination" });
    expect(termination.getAttribute("aria-current")).toBe("true");
    fireEvent.click(termination);
    expect(onSectionClick).toHaveBeenCalledWith("s2");
    rerender(<TableOfContents {...props} visibleSectionUuids={new Set(["s2"])} />);
    expect(screen.getByRole("button", { name: /Termination/ })).toBeTruthy();
    expect(screen.queryByRole("button", { name: /Reserved/ })).toBeNull();
  });

  it("aligns section numbers, preserves full accessible titles and keeps matched status distinct", () => {
    const onSectionClick = vi.fn();
    const xml = XML.replace(
      "</article>",
      '<section title="§ 1.08 Notices &amp; Consents" uuid="s22"></section>' +
      '<section title="Miscellaneous" uuid="s23"></section></article>',
    );
    const props = {
      xmlContent: xml,
      targetSectionUuid: "s21",
      matchedSectionUuids: new Set(["s21"]),
      onSectionClick,
    };
    const { rerender } = render(<TableOfContents {...props} />);
    const match = screen.getByRole("button", {
      name: "Go to section: Section 1.07 Effect of the Merger.",
      description: "Matched",
    });
    expect(match.getAttribute("aria-current")).toBe("true");
    expect(match.querySelector('[title="Matched"]')).toBeTruthy();
    expect(match.textContent).toBe("1.07 Effect of the Merger.");
    const other = screen.getByRole("button", { name: "Go to section: § 1.08 Notices & Consents" });
    expect(other.firstElementChild?.textContent?.trim()).toBe("1.08");
    expect(other.lastElementChild?.textContent).toBe("Notices & Consents");
    expect(other.querySelector("svg")).toBeNull();
    expect(screen.getByText("Miscellaneous").previousElementSibling?.textContent).toBe("");
    fireEvent.click(other);
    expect(onSectionClick).toHaveBeenCalledWith("s22");
    rerender(<TableOfContents {...props} activeItemId="s22" />);
    expect(other.getAttribute("aria-current")).toBe("true");
    expect(match.hasAttribute("aria-current")).toBe(false);
    expect(screen.getByRole("button", { description: "Matched" })).toBe(match);
  });

  it("separates disclosure from navigation and keeps filtered results expanded", () => {
    const onSectionClick = vi.fn();
    const onAnchorClick = vi.fn();
    const props = { xmlContent: XML, onSectionClick, onAnchorClick };
    const { rerender } = render(<TableOfContents {...props} />);
    const toggle = screen.getByRole("button", { name: /^Expand ARTICLE II/ });
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(toggle);
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(onSectionClick).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: /^Go to section: ARTICLE II/ }));
    expect(onSectionClick).toHaveBeenCalledWith("a2");
    expect(screen.getByText("Effect of the Merger.")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Collapse Body" }));
    expect(onAnchorClick).not.toHaveBeenCalled();
    expect(screen.queryByText("Effect of the Merger.")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Go to section: Body" }));
    expect(onAnchorClick).toHaveBeenCalledWith("agreement-region-body");
    rerender(<TableOfContents {...props} visibleSectionUuids={new Set(["s21"])} />);
    expect(screen.getByText("Effect of the Merger.")).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^(Expand|Collapse)/ })).toBeNull();
    rerender(<TableOfContents {...props} visibleSectionUuids={new Set()} />);
    expect(screen.getByText("No sections of this type.")).toBeTruthy();
  });

  it("scrolls the current row clear of a wrapped sticky article inside the panel", async () => {
    const onHide = vi.fn();
    render(
      <ReaderContentsPanel stickyBottom={120} onHide={onHide}>
        <TableOfContents xmlContent={XML} activeItemId="s21" onSectionClick={vi.fn()} scrollable={false} />
      </ReaderContentsPanel>,
    );
    const panel = screen.getByRole("complementary", { name: "Contents" });
    const scroller = panel.lastElementChild as HTMLElement;
    const article = screen.getByRole("button", { name: /^Go to section: ARTICLE II/ }).parentElement!;
    const section = screen.getByRole("button", { name: /Section 1.07/ });
    // jsdom does not lay out the wrapped heading or apply the Tailwind utilities.
    scroller.style.overflowY = "auto";
    Object.defineProperties(scroller, {
      scrollHeight: { value: 1600 },
      clientHeight: { value: 400 },
    });
    scroller.scrollTop = 300;
    scroller.scrollTo = vi.fn();
    scroller.getBoundingClientRect = () => new DOMRect(0, 160, 300, 400);
    article.getBoundingClientRect = () => new DOMRect(0, 160, 300, 58);
    section.getBoundingClientRect = () => new DOMRect(0, 180, 300, 32);
    fireEvent.pointerEnter(section);
    await waitFor(() => expect(scroller.scrollTo).toHaveBeenCalledWith({ top: 254, behavior: "auto" }));
    fireEvent.click(screen.getByRole("button", { name: "Hide contents" }));
    expect(onHide).toHaveBeenCalledOnce();
  });
});

describe("subsections in the contents panel", () => {
  it("brackets a number the filing does not print and names it for screen readers", () => {
    renderWith([sub("2.1(a)", { inferred: true })]);
    const button = screen.getByRole("button", {
      name: "2.1(a), number not printed in the filing",
    });
    expect(button.textContent).toBe("[2.1(a)]");
    expect(button.getAttribute("title")).toBe(
      "The filed text does not print the number 2.1(a). It comes from the agreement's own references and section order.",
    );
  });

  it("leaves a printed number and printed words as they are", () => {
    renderWith([sub("2.1(a)"), sub("2.1(b)", { inferred: true, title: "(b) Each share" })]);
    const plain = screen.getByRole("button", { name: "2.1(a)" });
    expect(plain.getAttribute("aria-label")).toBeNull();
    const worded = screen.getByRole("button", { name: "(b) Each share" });
    expect(worded.getAttribute("title")).toBe("(b) Each share");
  });
});

describe("extractTOCFromXML", () => {
  it("keeps standalone sections and self-closing articles in document order", () => {
    const xml = '<document><frontMatter/><body>' +
      '<section uuid="pre" title="Opening"/><article uuid="a" title="Reserved"/>' +
      '<section uuid="mid" title="Recitals"/>' +
      '<article uuid="b" title="Terms"><section uuid="in" title="Notices &amp; Consents"/></article>' +
      '<section uuid="post" title="Closing"/></body><sigPages/></document>';
    const items = extractTOCFromXML(xml);
    expect(items.map(item => item.anchorId)).toEqual([
      "agreement-region-frontMatter", "agreement-region-body", "agreement-region-sigPages",
    ]);
    const headings = items[1].children!;
    expect(headings.map(item => item.sectionUuid)).toEqual(["pre", "a", "mid", "b", "post"]);
    expect(headings[1].children).toEqual([]);
    expect(headings[3].children).toMatchObject([{ sectionUuid: "in", title: "Notices & Consents" }]);
  });

  it("keeps standalone sections in a fragment without regions or articles", () => {
    const xml = '<section uuid="s1" title="A"/><!-- <section uuid="ignored"/> --><section uuid="s2" title="B"/>';
    expect(extractTOCFromXML(xml).map(item => item.sectionUuid)).toEqual(["s1", "s2"]);
    expect(extractTOCFromXML("")).toEqual([]);
  });

  it("keeps large groups separate from their standalone siblings", () => {
    const sections = (count: number, prefix: string) =>
      Array.from({ length: count }, (_, i) =>
        `<section uuid="${prefix}-${i}" title="S ${i}"><text>t</text></section>`,
      ).join("\n");
    const content = `<article uuid="a">${sections(250, "in")}</article>${sections(500, "out")}`;
    const headings = extractTOCFromXML(content);
    expect(headings).toHaveLength(501);
    expect(headings[0].children).toHaveLength(250);
    expect(headings[0].children?.at(-1)?.sectionUuid).toBe("in-249");
    expect(headings.at(-1)?.sectionUuid).toBe("out-499");
  });
});
