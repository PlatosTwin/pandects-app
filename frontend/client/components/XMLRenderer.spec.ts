// @vitest-environment jsdom
import { createElement, act } from "react";
import { createRoot } from "react-dom/client";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { XMLRenderer } from "./XMLRenderer";
import { excerptRange, locateExcerpt, pointSelector } from "./reader/excerpt-location";
import type { FindTerm } from "./reader/find-highlight";

const findTerm = (query: string): FindTerm => ({ id: 1, query, color: "Gold" });

describe("XMLRenderer table of contents rendering", () => {
  it("normalizes TOC rows from nested text tags", () => {
    const markup = renderToStaticMarkup(
      createElement(XMLRenderer, {
        xmlContent: `
          <document>
            <tableOfContents>
              <text>ARTICLE I THE MERGER                                                                                                   6</text>
              <text>1.4     Certificate of Formation and Bylaws of the Surviving Corporation                                               6</text>
              <text>1.5     Directors and Officers                                                                                         6</text>
            </tableOfContents>
          </document>
        `,
      }),
    );

    expect(markup).toContain("text-right tabular-nums");
    expect(markup).toContain("role=\"list\"");
    expect(markup).toContain("role=\"listitem\"");
    expect(markup).toContain("ARTICLE I THE MERGER</span><span class=\"w-10 shrink-0 text-right tabular-nums text-muted-foreground\">6</span>");
    expect(markup).toContain("1.4 Certificate of Formation and Bylaws of the Surviving Corporation</span><span class=\"w-10 shrink-0 text-right tabular-nums text-muted-foreground\">6</span>");
    expect(markup).not.toContain(">1.4     Certificate of Formation and Bylaws of the Surviving Corporation");
  });

  it("shows the definitions that stand in the contents block, with a target for their links", () => {
    const markup = renderToStaticMarkup(
      createElement(XMLRenderer, {
        xmlContent: `
          <document>
            <tableOfContents>
              <text>16 Miscellaneous........ 53</text>
              <pageUUID>6a93286e</pageUUID>
              <text>INDEX OF DEFINITIONS</text>
              <definition term="aktg">
                <text>"AKTG" shall mean German Stock Corporation Act;</text>
                <page>vi</page>
                <text>"BGB" shall mean German Civil Code;</text>
              </definition>
            </tableOfContents>
          </document>
        `,
      }),
    );

    expect(markup).toMatch(/data-anchor="tableOfContents\/2"[^>]*><span[^>]*>&quot;AKTG&quot; shall mean German Stock Corporation Act;</);
    expect(markup).toMatch(/data-anchor="tableOfContents\/3"[^>]*><span[^>]*>&quot;BGB&quot; shall mean German Civil Code;</);
    expect(markup).not.toContain("6a93286e");
    expect(markup).not.toContain(">vi<");
  });

  it("renders a deduplicated heading and aligned entry rows", () => {
    const markup = renderToStaticMarkup(
      createElement(XMLRenderer, {
        xmlContent: `
          <document>
            <tableOfContents>
              <text>TABLE OF SCHEDULES AND EXHIBITS</text>
              <text>Schedule A - Definitions ix</text>
              <text>TABLE OF SCHEDULES AND EXHIBITS</text>
              <text>Exhibit B - Form of Certificate x</text>
            </tableOfContents>
          </document>
        `,
      }),
    );

    expect(markup).toContain(
      "text-xs font-semibold uppercase tracking-[0.2em] text-muted-foreground",
    );
    expect(markup).toContain(
      ">TABLE OF SCHEDULES AND EXHIBITS</div>",
    );
    expect(markup).toContain(
      "Schedule A - Definitions</span><span class=\"w-10 shrink-0 text-right tabular-nums text-muted-foreground\">ix</span>",
    );
    expect(markup).toContain(
      "Exhibit B - Form of Certificate</span><span class=\"w-10 shrink-0 text-right tabular-nums text-muted-foreground\">x</span>",
    );
    expect(markup.match(/TABLE OF SCHEDULES AND EXHIBITS/g)).toHaveLength(1);
  });
});

const AGREEMENT_FIXTURE = `<?xml version="1.0"?>
<document>
  <metadata><text>meta content</text></metadata>
  <frontMatter><text>AGREEMENT AND PLAN OF MERGER</text><pageUUID/></frontMatter>
  <body>
    <article uuid="a-1" title="ARTICLE I &amp; THE MERGER">
      <section uuid="s-1" title="Section 1.1 The Merger">
        <text>The merger text.</text>
        <pageUUID/>
        <definition>Some definition</definition>
      </section>
      <section uuid="s-2" title="Section 1.2 Closing">
        <text>Closing text.</text>
      </section>
    </article>
  </body>
  <sigPages><text>Signatures here</text></sigPages>
</document>`;

describe("XMLRenderer anchors and structure", () => {
  const markup = renderToStaticMarkup(
    createElement(XMLRenderer, {
      xmlContent: AGREEMENT_FIXTURE,
    }),
  );

  it("renders region anchors with stable ids and data attributes", () => {
    expect(markup).toContain('id="agreement-region-frontMatter"');
    expect(markup).toContain('data-reader-region="frontMatter"');
    expect(markup).toContain('id="agreement-region-body"');
    expect(markup).toContain('id="agreement-region-sigPages"');
  });

  it("renders section anchors as data-section-uuid attributes", () => {
    expect(markup).toContain('data-section-uuid="a-1"');
    expect(markup).toContain('data-section-uuid="s-1"');
    expect(markup).toContain('data-section-uuid="s-2"');
    expect(markup).toContain('data-article-header="true"');
  });

  it("decodes entities in article and section titles", () => {
    // Articles are h2 under the agreement's h1; their sections are h3.
    expect(markup).toContain("ARTICLE I &amp; THE MERGER</h2>");
    const heading = new DOMParser().parseFromString(markup, "text/html").querySelector("h3");
    expect(heading?.getAttribute("aria-label")).toBe("Section 1.1 The Merger");
    expect(heading?.querySelector("[aria-hidden]")?.textContent).toBe("§1.1");
    expect(heading?.textContent).toContain("The Merger");
  });

  it("omits metadata content", () => {
    expect(markup).not.toContain("meta content");
  });

  it("renders collapse toggles for articles and sections", () => {
    expect(markup.match(/data-collapse-toggle="true"/g)).toHaveLength(3);
  });

  it("renders only body content when showBodyOnly is set", () => {
    const bodyOnly = renderToStaticMarkup(
      createElement(XMLRenderer, {
        xmlContent: AGREEMENT_FIXTURE,
        showBodyOnly: true,
      }),
    );
    expect(bodyOnly).not.toContain("agreement-region");
    expect(bodyOnly).not.toContain("AGREEMENT AND PLAN OF MERGER");
    expect(bodyOnly).toContain('data-section-uuid="s-1"');
  });
});

describe("XMLRenderer unparseable content fallback", () => {
  const expectFallback = (xmlContent: string) => {
    const markup = renderToStaticMarkup(
      createElement(XMLRenderer, { xmlContent }),
    );
    expect(markup).toContain("Unable to render this document");
    expect(markup).toContain('role="alert"');
  };

  it("shows the fallback for empty content", () => {
    expectFallback("");
  });

  it("shows the fallback for whitespace-only content", () => {
    expectFallback("   \n  ");
  });

  it("shows the fallback for content with nothing renderable", () => {
    expectFallback('<?xml version="1.0"?><!-- only a comment -->');
  });

  it("still renders recoverable malformed content as text", () => {
    const markup = renderToStaticMarkup(
      createElement(XMLRenderer, { xmlContent: "<text>abc" }),
    );
    expect(markup).not.toContain("Unable to render this document");
    expect(markup).toContain("&lt;text&gt;abc");
  });
});

describe("XMLRenderer memoized subtree rendering", () => {
  it("re-renders only affected subtrees on current-match change, and keeps collapse/auto-expand working", () => {
    (
      globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }
    ).IS_REACT_ACT_ENVIRONMENT = true;

    let body = "";
    for (let i = 0; i < 300; i++) {
      body += `<article uuid="a-${i}" title="ARTICLE ${i}"><section uuid="s-${i}" title="Section ${i}"><text>Body text for section ${i}. Lorem ipsum dolor sit amet.</text></section></article>`;
    }
    const xml = `<document><body>${body}</body></document>`;

    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);

    // A stable renderSectionActions runs once per section node render, so
    // its calls count which section subtrees rendered.
    const renderedSections: string[] = [];
    const renderSectionActions = ({ uuid }: { uuid: string }) => {
      renderedSections.push(uuid);
      return null;
    };
    const render = (current: string | null, reveal?: { uuid: string; seq: number }) =>
      act(() => {
        root.render(
          createElement(XMLRenderer, {
            xmlContent: xml,
            currentMatchUuid: current,
            revealRequest: reveal ?? null,
            renderSectionActions,
          }),
        );
      });

    render(null);
    expect(renderedSections).toHaveLength(300);

    // Memoized subtrees make a current-match change render only the path to
    // that section, not the whole 300-section document.
    renderedSections.length = 0;
    render("s-150");
    expect(container.querySelector('[data-matched="current"]')?.getAttribute("data-section-uuid")).toBe("s-150");
    expect(renderedSections).toEqual(["s-150"]);

    // Moving the match renders only the old and the new section.
    renderedSections.length = 0;
    render("s-7");
    expect(renderedSections.sort()).toEqual(["s-150", "s-7"]);

    // Collapse a section via its toggle and verify only it collapses.
    const target = container.querySelector('[data-section-uuid="s-10"]');
    const toggle = target?.querySelector(
      '[data-collapse-toggle="true"]',
    ) as HTMLButtonElement;
    act(() => {
      toggle.click();
    });
    expect(
      container.querySelector('[data-section-uuid="s-10"]')?.textContent,
    ).not.toContain("Body text for section 10.");
    expect(container.innerHTML).toContain("Body text for section 11.");

    // Revealing a section inside a collapsed ancestor auto-expands it.
    render("s-10", { uuid: "s-10", seq: 1 });
    expect(
      container.querySelector('[data-section-uuid="s-10"]')?.textContent,
    ).toContain("Body text for section 10.");

    act(() => {
      root.unmount();
    });
    container.remove();
  });
});

describe("XMLRenderer reader markers", () => {
  it("restores the selected heading prefix and caption across Find changes", () => {
    const render = (find: boolean, title = "Section 5.2 Expenses") => {
      const root = document.createElement("div");
      root.innerHTML = renderToStaticMarkup(createElement(XMLRenderer, {
        xmlContent: `<document><body><section uuid="s52" title="${title}"><text>Section 5.2 Expenses</text></section></body></document>`,
        findTerms: find ? [findTerm("Section 5.2")] : [],
      }));
      return root;
    };
    const expanded = render(true);
    const compact = render(false);
    const select = (root: Element, offset: number, numberOnly = false) => {
      const range = document.createRange();
      const heading = root.querySelector("h3")!;
      range.selectNodeContents(numberOnly ? heading.firstChild! : heading);
      range.setStart(heading.firstChild!.firstChild!, offset);
      return locateExcerpt(root, range, "body");
    };
    const restore = (root: Element, location: ReturnType<typeof select>, quote: string) => {
      const range = excerptRange(root, root.querySelector(pointSelector(location.start))!, location, quote);
      if (range) expect(root.querySelector("h3")!.contains(range.endContainer)).toBe(true);
      return range?.toString();
    };
    const whole = select(expanded, 0);
    expect(restore(compact, whole, "Section 5.2 Expenses")).toBe("§5.2Expenses");
    expect(restore(compact, select(expanded, 8), "5.2 Expenses")).toBe("5.2Expenses");
    expect(restore(compact, select(expanded, 0, true), "Section 5.2")).toBe("§5.2");
    expect(restore(expanded, select(compact, 0), "§5.2Expenses")).toBe("Section 5.2 Expenses");
    expect(restore(expanded, select(compact, 1), "5.2\nExpenses")).toBe("5.2 Expenses");
    expect(restore(compact, select(compact, 0), "§5.2\nExpenses")).toBe("§5.2Expenses");
    expect(restore(render(false, "Section 5.2 Payments"), whole, "Section 5.2 Expenses")).toBeUndefined();
    expect(restore(render(false, "Section 5.3 Expenses"), whole, "Section 5.2 Expenses")).toBeUndefined();
  });

  it("keeps a caption excerpt off identical body text with and without Find", () => {
    const xmlContent = '<document><body><section uuid="s52" title="Section 5.2 Expenses">' +
      '<text>Expenses incurred by the parties.</text></section></body></document>';
    const view = (term?: string) => {
      const root = document.createElement("div");
      root.innerHTML = renderToStaticMarkup(createElement(XMLRenderer, {
        xmlContent, findTerms: term ? [findTerm(term)] : [],
      }));
      return root;
    };
    const expanded = view("Section 5.2");
    const range = document.createRange();
    const caption = expanded.querySelector("h3")!.lastChild!;
    range.selectNodeContents(caption);
    expect(range.toString()).toBe(" Expenses");
    const location = locateExcerpt(expanded, range, "body");
    const point = { kind: "section" as const, key: "s52" };
    expect(location).toEqual({ region: "body", start: { ...point, offset: 4 }, end: { ...point, offset: 12 } });
    const prefix = expanded.querySelector("h3 mark")!.firstChild!;
    range.setStart(prefix, "Section ".length);
    range.setEnd(prefix, "Section 5.2".length);
    const number = locateExcerpt(expanded, range, "body");
    for (const root of [view(), view("Expenses"), expanded]) {
      const block = root.querySelector(pointSelector(location.start))!;
      const restored = excerptRange(root, block, location, "Expenses");
      expect(restored?.toString()).toBe("Expenses");
      expect(root.querySelector("h3")!.contains(restored!.startContainer)).toBe(true);
      expect(excerptRange(root, block, number, "5.2")?.toString()).toBe("5.2");
    }
    // With a compact heading, these old section offsets fall on the first body word.
    const compact = view();
    const legacy = { region: "body", start: { ...point, offset: 12 }, end: { ...point, offset: 20 } };
    expect(excerptRange(compact, compact.querySelector(pointSelector(legacy.start))!, legacy, "Expenses")).toBeNull();
  });

  const xml =
    '<document><body><article title="ARTICLE I" uuid="a1">' +
    '<section title="1.1 First" uuid="s1"><text>Alpha text.</text></section>' +
    '<section title="1.2 Second" uuid="s2"><text>Beta text.</text></section>' +
    '<section title="1.3 Third" uuid="s3"><text>Gamma text.</text></section>' +
    "</article></body></document>";

  it("marks matched sections persistently and the current one distinctly", () => {
    const html = renderToStaticMarkup(
      createElement(XMLRenderer, {
        xmlContent: xml,
        matchedSectionUuids: new Set(["s1", "s3"]),
        currentMatchUuid: "s3",
      }),
    );
    const doc = new DOMParser().parseFromString(html, "text/html");
    const marker = (uuid: string) =>
      doc.querySelector(`[data-section-uuid="${uuid}"]`)?.getAttribute("data-matched");
    expect(marker("s1")).toBe("true");
    expect(marker("s2")).toBeNull();
    expect(marker("s3")).toBe("current");
    expect(doc.querySelectorAll("[data-matched]")).toHaveLength(2);
    expect(doc.querySelector('[data-matched="true"] .sr-only')?.textContent).toBe("Matched");
    expect(doc.querySelector('[data-matched="current"] .sr-only')?.textContent).toBe("Current match");
    expect(doc.querySelector('[data-matched="current"] h3 span')?.className).toContain("before:bg-vermilion");
  });

  it("leaves the phone's folding of spaces to CSS, so a rotation renders nothing again", () => {
    const markup = renderToStaticMarkup(createElement(XMLRenderer, {
      xmlContent: '<document><body><section uuid="s1" title="1.1 Test"><text>Two  spaces</text></section></body></document>',
    }));
    const text = new DOMParser().parseFromString(markup, "text/html").querySelector('[data-section-uuid="s1"] .agreement-children span');
    expect(text?.classList).toContain("whitespace-pre-wrap");
    expect(text?.classList).toContain("max-md:not-print:whitespace-pre-line");
  });

  it("keeps a phrase marked across a page break only in the matching section", () => {
    const markup = renderToStaticMarkup(
      createElement(XMLRenderer, {
        xmlContent:
          '<document><body><section uuid="s1" title="1.1 Liability">' +
          '<text>(a) Pay the reverse</text><pageUUID>p1</pageUUID><text>termination fee.</text>' +
          '</section><section uuid="s2" title="1.2 Other"><text>reverse termination fee</text></section>' +
          "</body></document>",
        matchedSectionUuids: new Set(["s1"]),
        searchPattern: /reverse\s+termination fee/gi,
      }),
    );
    const doc = new DOMParser().parseFromString(markup, "text/html");
    expect(Array.from(doc.querySelectorAll("mark.search-hit"), hit => hit.textContent)).toEqual([
      "reverse", "termination fee",
    ]);
    const paragraphs = doc.querySelectorAll('[data-section-uuid="s1"] .agreement-children > div');
    expect(paragraphs[0].className).toContain("-indent-");
    expect(paragraphs[2].className).not.toContain("-indent-");
  });

  it("keeps the same spaces and line breaks while searching and using Find", () => {
    const xmlContent = '<document><body><section uuid="s1" title="1.1 Test">' +
      '<text>First\r\nSecond&#160;line.</text></section></body></document>';
    for (const options of [{}, { searchPattern: /second line/gi }, { findTerms: [findTerm("second line")] }]) {
      const html = renderToStaticMarkup(createElement(XMLRenderer, {
        xmlContent,
        matchedSectionUuids: new Set(["s1"]),
        ...options,
      }));
      const doc = new DOMParser().parseFromString(html, "text/html");
      expect(doc.querySelector(".agreement-children")?.textContent).toBe("First\nSecond line.");
      if (Object.keys(options).length) expect(doc.querySelector("mark")?.textContent).toBe("Second line");
    }
  });

  it("keeps Find independent from the originating query, including the original heading", () => {
    const html = renderToStaticMarkup(
      createElement(XMLRenderer, {
        xmlContent: AGREEMENT_FIXTURE,
        matchedSectionUuids: new Set(["s-1"]),
        searchPattern: /merger/gi,
        findTerms: [findTerm("Section 1.1")],
      }),
    );
    const doc = new DOMParser().parseFromString(html, "text/html");
    expect(doc.querySelector("mark.search-hit")).toBeNull();
    expect(doc.querySelector("h3 mark[data-find-hit]")?.textContent).toBe("Section 1.1");
  });

  it("renders per-section actions only for sections", () => {
    const seen: string[] = [];
    renderToStaticMarkup(
      createElement(XMLRenderer, {
        xmlContent: xml,
        renderSectionActions: ({ uuid }) => {
          seen.push(uuid);
          return null;
        },
      }),
    );
    expect(seen).toEqual(["s1", "s2", "s3"]);
  });

  it("highlights find hits only where the query occurs", () => {
    const html = renderToStaticMarkup(
      createElement(XMLRenderer, { xmlContent: xml, findTerms: [findTerm("beta")] }),
    );
    expect(html.match(/<mark /g)).toHaveLength(1);
    expect(html).toContain(">Beta</mark>");
  });
});
