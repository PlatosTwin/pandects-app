// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { TableOfContents, standaloneSectionAttributes } from "@/components/TableOfContents";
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

  it("retains article and region navigation and expands filtered results", () => {
    const onSectionClick = vi.fn();
    const onAnchorClick = vi.fn();
    const props = { xmlContent: XML, onSectionClick, onAnchorClick };
    const { rerender } = render(<TableOfContents {...props} />);
    const article = screen.getByRole("button", { name: /ARTICLE II EFFECT OF THE MERGER/ });
    expect(article.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(article);
    expect(onSectionClick).toHaveBeenCalledWith("a2");
    expect(screen.getByText("Effect of the Merger.")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /Go to section: Body/ }));
    expect(onAnchorClick).toHaveBeenCalledWith("agreement-region-body");
    expect(screen.queryByText("Effect of the Merger.")).toBeNull();
    rerender(<TableOfContents {...props} visibleSectionUuids={new Set(["s21"])} />);
    expect(screen.getByText("Effect of the Merger.")).toBeTruthy();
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
    const article = screen.getByRole("button", { name: /ARTICLE II/ });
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

describe("standaloneSectionAttributes", () => {
  // The regex the scan replaced. It is quadratic, so it only runs here.
  const reference = (content: string) =>
    [...content.matchAll(/<section([^>]*)>(?!.*<\/article>)/gs)].map((match) => match[1]);

  const sections = (count: number, prefix: string) =>
    Array.from(
      { length: count },
      (_, i) => `<section uuid="${prefix}-${i}" title="S ${i}">\n<text>t</text>\n</section>`,
    ).join("\n");

  const documents: Record<string, string> = {
    "no </article>": sections(3, "a"),
    "sections before and after the last </article>":
      `${sections(2, "pre")}<article uuid="x"><section uuid="in"><text>in</text></section></article>` +
      `${sections(2, "mid")}<article uuid="y"></article>\n${sections(2, "post")}`,
    "nested tags and attributes": `<article><section a="1"><section b="2"><definition>d</definition></section></section></article><section c="<sectionx"><section d="</article>"><sections e="3">`,
    "only articles": `<article><section uuid="1"></section></article>`,
    empty: "",
  };

  for (const [name, content] of Object.entries(documents)) {
    it(`matches the old regex: ${name}`, () => {
      expect(standaloneSectionAttributes(content)).toEqual(reference(content));
    });
  }

  it("keeps the sections after the last article, in order", () => {
    expect(
      standaloneSectionAttributes(documents["sections before and after the last </article>"]),
    ).toEqual([' uuid="post-0" title="S 0"', ' uuid="post-1" title="S 1"']);
  });

  it("matches the old regex on a large document", () => {
    // Kept small because the old pattern is quadratic and slow at scale.
    const content = `<article uuid="a">${sections(250, "in")}</article>${sections(500, "out")}`;
    const result = standaloneSectionAttributes(content);
    expect(result).toHaveLength(500);
    expect(result).toEqual(reference(content));
  });
});
