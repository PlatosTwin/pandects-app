// @vitest-environment jsdom
import type { ReactNode } from "react";
import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { XMLRenderer } from "@/components/XMLRenderer";
import type { ReadingOptions } from "./reader-preferences";
import { decorateReadingText } from "./reading-text";

afterEach(cleanup);

function show(
  text: string,
  options: ReadingOptions,
  rendered: ReactNode = text,
) {
  const { container } = render(<div>{decorateReadingText(text, rendered, options)}</div>);
  expect(container.textContent).toBe(text);
  return container;
}

describe("reading tools", () => {
  it("leaves the rendered tree alone by default and when nothing qualifies", () => {
    const text = "Section 4.2(a) by A. Smith";
    const rendered = <mark>{text}</mark>;
    expect(decorateReadingText(text, rendered)).toBe(rendered);
    expect(decorateReadingText(text, rendered, {
      parentheticals: "accent", largePeriods: true,
    })).toBe(rendered);
    const aside = <mark>(as agreed).</mark>;
    expect(decorateReadingText("(as agreed).", aside, {
      parentheticals: "normal", largePeriods: false,
    })).toBe(aside);
  });

  it.each(["fade", "accent"] as const)("applies %s once to nested phrases, leaving labels alone", (mode) => {
    const text = "(a)(i) (ii) (1) (A) (aa) (XIV) ( 2 ) Pay (in cash (if available)) or (by check) to (LLC).";
    const container = show(text, { parentheticals: mode, largePeriods: false });
    const spans = container.querySelectorAll(".reader-parenthetical-" + mode);
    expect(Array.from(spans, (span) => span.textContent)).toEqual([
      "(in cash (if available))", "(by check)", "(LLC)",
    ]);
    expect(container.querySelector(".reader-period")).toBeNull();
  });

  it("excludes embedded list labels and stops at unbalanced punctuation", () => {
    const text = "Read (except under (i) or (ii)) and (unfinished ) ) (unclosed (valid) tail";
    const container = show(text, { parentheticals: "fade", largePeriods: false });
    const spans = container.querySelectorAll(".reader-parenthetical-fade");
    expect(Array.from(spans, (span) => span.textContent).join(""))
      .toBe("(except under  or )(unfinished )(valid)");
  });

  it("distinguishes sentence ends from list markers, citations, abbreviations and decimals", () => {
    const text = "1. Dr. R. Smith of Acme Inc. cites No. 42, e.g. U.S. law, for $1.25. " +
      "See Section 2.4(a). (This survives.) “Agreed.”\nSection 7.3. This ends... here.";
    const container = show(text, { parentheticals: "normal", largePeriods: true });
    for (const period of container.querySelectorAll(".reader-period")) {
      expect(period.textContent).toBe(".");
      period.textContent = "•";
    }
    expect(container.textContent).toBe(
      "1. Dr. R. Smith of Acme Inc. cites No. 42, e.g. U.S. law, for $1.25• " +
      "See Section 2.4(a)• (This survives•) “Agreed•”\nSection 7.3. This ends... here•",
    );
  });

  it("preserves a single link, term and hit even across decoration boundaries", () => {
    const container = show(
      "🖋 Pay (see Section 2 and Buyer. Then close.)",
      { parentheticals: "accent", largePeriods: true },
      [
        <mark key="find" data-find-hit="1">🖋 Pay (see</mark>,
        " ",
        <a key="ref" href="#section">Section <mark className="search-hit">2</mark></a>,
        [" and ", <span key="term" data-term-id="2">Buyer</span>],
        ". Then close.)",
      ],
    );
    expect(container.querySelectorAll("[data-find-hit]")).toHaveLength(1);
    expect(container.querySelector("[data-find-hit] .reader-parenthetical-accent")?.textContent)
      .toBe("(see");
    expect(container.querySelectorAll("a")).toHaveLength(1);
    expect(container.querySelector('a[href="#section"] .search-hit')?.textContent).toBe("2");
    expect(container.querySelector("[data-term-id] .reader-parenthetical-accent")?.textContent)
      .toBe("Buyer");
    expect(container.querySelectorAll(".reader-period.reader-parenthetical-accent")).toHaveLength(2);
  });

  it("updates mobile body text in place without changing headings or splitting a Find hit", () => {
    const props = {
      xmlContent: '<document><body><section uuid="s1" title="Section 1.1 Price (Cash).">' +
        '<text>(a) Pay (in cash). Then close.</text></section></body></document>',
      isMobile: true,
      findTerms: [{ id: 1, query: "cash). Then", color: "Gold" }] as const,
    };
    const { container, rerender } = render(<XMLRenderer {...props} />);
    const original = container.textContent;
    const hit = container.querySelector("[data-find-hit]");
    expect(hit?.textContent).toBe("cash). Then");
    rerender(
      <XMLRenderer {...props} readingOptions={{ parentheticals: "fade", largePeriods: true }} />,
    );
    expect(container.textContent).toBe(original);
    expect(container.querySelector("h3 .reader-parenthetical-fade")).toBeNull();
    expect(container.querySelectorAll(".reader-period")).toHaveLength(2);
    expect(container.querySelector("[data-find-hit]")).toBe(hit);
    expect(hit?.querySelector(".reader-parenthetical-fade")?.textContent).toBe("cash)");
    rerender(<XMLRenderer {...props} />);
    expect(container.querySelector(".reader-period, .reader-parenthetical-fade")).toBeNull();
  });
});
