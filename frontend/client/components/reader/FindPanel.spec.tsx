// @vitest-environment jsdom
import { useRef } from "react";
import { MemoryRouter } from "react-router-dom";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { XMLRenderer } from "@/components/XMLRenderer";
import { FindPanel } from "./FindPanel";
import { useFindInDocument } from "./use-find-in-document";
import { ReaderBackLink } from "./ReaderBackLink";
import { parseAgreementOrigin } from "@/lib/agreement-links";
import { keywordHighlightPattern } from "@/pages/search/Highlight";

afterEach(cleanup);

const XML =
  '<document><body><article title="ARTICLE I Defined Terms" uuid="a1">' +
  '<section title="1.1 Indemnified Party" uuid="s1"><text>The Indemnified Party shall notify.</text></section>' +
  '<section title="1.2 Other" uuid="s2"><text>Nothing to see here.</text></section>' +
  '<section title="1.3 Claims" uuid="s3"><text>Each indemnified party may claim.</text></section>' +
  "</article></body></document>";

function Harness({ onClose = () => {}, xml = XML, mobile = false, searchPattern }: {
  onClose?: () => void;
  xml?: string;
  mobile?: boolean;
  searchPattern?: RegExp;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const find = useFindInDocument({ containerRef, topOffset: 0, debounceMs: 0 });
  return (
    <>
      <FindPanel onClose={onClose} find={find} />
      <div ref={containerRef}>
        <XMLRenderer
          xmlContent={xml}
          isMobile={mobile}
          findTerms={find.appliedTerms}
          searchPattern={searchPattern}
          currentMatchUuid={searchPattern ? "s1" : null}
        />
      </div>
    </>
  );
}

function currentHitText(container: HTMLElement) {
  return container.querySelector("mark[data-find-current]")?.textContent ?? null;
}

describe("find in agreement", () => {
  it("keeps printed ligatures and source offsets from search through Find", async () => {
    window.scrollTo = vi.fn();
    const xml = '<document><body><section uuid="s1" title="1.1 Terms">' +
      '<text>Oﬃce. Conﬁdential</text><page>42</page><text>Inﬂuence. Confidential Influence.</text>' +
      '</section></body></document>';
    const query = "confidential influence";
    const { container } = render(<Harness xml={xml} searchPattern={keywordHighlightPattern(query)!} />);
    const marked = (selector: string) => Array.from(container.querySelectorAll(selector), m => m.textContent);
    const printed = ["Conﬁdential", "Inﬂuence", "Confidential Influence"];
    expect(marked("mark.search-hit")).toEqual(printed);
    const input = screen.getByRole("searchbox");
    for (const value of [query, "Conﬁdential Inﬂuence"]) {
      fireEvent.change(input, { target: { value } });
      await screen.findByText("1 of 2");
      expect(marked("mark[data-find-hit]")).toEqual(printed);
    }
    fireEvent.change(input, { target: { value: "f" } });
    await screen.findByText("1 of 5");
    expect(marked("mark[data-find-hit]")).toEqual(["ﬃ", "ﬁ", "ﬂ", "f", "f"]);
    fireEvent.change(input, { target: { value: "" } });
    expect(marked("mark.search-hit")).toEqual(printed);
  });

  it("finds and highlights a word with or without its accents", async () => {
    window.scrollTo = vi.fn();
    const xml = '<document><body><section uuid="s1" title="1.1 Agent">' +
      "<text>Société Générale, Socie\u0301te\u0301 Générale, Societe Generale. Søciete</text>" +
      "</section></body></document>";
    const printed = ["Société Générale", "Socie\u0301te\u0301 Générale", "Societe Generale"];
    for (const query of ["societe generale", "Société Générale"]) {
      const { container, unmount } = render(<Harness xml={xml} searchPattern={keywordHighlightPattern(query)!} />);
      const marked = (selector: string) => Array.from(container.querySelectorAll(selector), m => m.textContent);
      expect(marked("mark.search-hit")).toEqual(printed);
      fireEvent.change(screen.getByRole("searchbox"), { target: { value: query } });
      await screen.findByText("1 of 3");
      expect(marked("mark[data-find-hit]")).toEqual(printed);
      unmount();
    }
  });

  it("matches typed quotes and dashes with printed ones, and printed with typed", async () => {
    window.scrollTo = vi.fn();
    const xml = '<document><body><section uuid="s1" title="1.1 Company’s Shares">' +
      "<text>The Company’s “Shares” and the Company's \"Shares\".</text>" +
      '<text>Sub‑Agent, pages 1–2; con\u00ADsent\u037E end</text>' +
      '</section></body></document>';
    const { container } = render(<Harness xml={xml} searchPattern={keywordHighlightPattern("company's")!} />);
    const marked = (selector: string) => Array.from(container.querySelectorAll(selector), m => m.textContent);
    expect(marked("mark.search-hit")).toEqual(["Company’s", "Company's"]);
    const input = screen.getByRole("searchbox");
    const find = async (value: string, count: number) => {
      fireEvent.change(input, { target: { value } });
      await waitFor(() => expect(screen.queryByText("1 of " + count)).toBeTruthy());
      return marked("mark[data-find-hit]");
    };
    for (const query of ["the company's", "the company’s"]) {
      expect(await find(query, 2)).toEqual(["The Company’s", "the Company's"]);
    }
    for (const query of ['"shares"', "“shares”"]) {
      expect(await find(query, 2)).toEqual(["“Shares”", '"Shares"']);
    }
    for (const query of ["sub-agent", "sub‑agent"]) expect(await find(query, 1)).toEqual(["Sub‑Agent"]);
    expect(await find("1-2", 1)).toEqual(["1–2"]);
    expect(await find("consent; end", 1)).toEqual(["con\u00ADsent\u037E end"]);
  });

  it("keeps the saved collapse state while Find holds every section open", async () => {
    render(<Harness />);
    const input = screen.getByRole("searchbox");
    const toggles = screen.getAllByRole<HTMLButtonElement>("button", { name: "Collapse section" });
    fireEvent.click(toggles[1]);
    fireEvent.change(input, { target: { value: "claims" } });
    await screen.findByText("1 of 1");
    expect(toggles.every(button => button.disabled && button.getAttribute("aria-expanded") === "true")).toBe(true);
    fireEvent.click(toggles[0]);
    fireEvent.change(input, { target: { value: "" } });
    expect(toggles.every(button => !button.disabled)).toBe(true);
    expect(toggles.map(button => button.getAttribute("aria-expanded"))).toEqual(["true", "false", "true", "true"]);
  });

  it.each([false, true])("counts a phrase across filing pages once and keeps both fragments active (mobile %s)", async (mobile) => {
    window.scrollTo = vi.fn();
    const xml = '<document><body><section uuid="s1" title="1.1 Fee">' +
      '<text>Pay the reverse</text><pageUUID>p1</pageUUID><page>42</page>' +
      '<text>termination fee. Reverse termination fee. Reverse</text>' +
      '</section><section uuid="s2" title="1.2 Other"><text>termination fee.</text></section>' +
      '</body></document>';
    const { container } = render(<Harness xml={xml} mobile={mobile} searchPattern={/Pay/gi} />);
    expect(container.querySelector("mark.search-hit")?.textContent).toBe("Pay");
    const input = screen.getByRole("searchbox");
    const active = () => Array.from(container.querySelectorAll("mark[data-find-current]"), m => m.textContent);
    const type = (value: string) => fireEvent.change(input, { target: { value } });
    type("reverse termination fee");
    await screen.findByText("1 of 2");
    expect(container.querySelector("mark.search-hit")).toBeNull();
    expect(active()).toEqual(["reverse", "termination fee"]);
    fireEvent.keyDown(input, { key: "Enter" });
    expect(active()).toEqual(["Reverse termination fee"]);
    fireEvent.keyDown(input, { key: "Enter", shiftKey: true });
    expect(active()).toEqual(["reverse", "termination fee"]);
    fireEvent.click(screen.getByRole("button", { name: "Add term" }));
    type("termination");
    await screen.findByText("1 of 3");
    expect(active()).toEqual(["termination"]);
    expect(container.querySelectorAll("mark[data-find-hit='1']")).toHaveLength(0);
    fireEvent.click(screen.getByRole("button", { name: "reverse termination fee" }));
    await screen.findByText("1 of 2");
    expect(active()).toEqual(["reverse", "termination fee"]);
    type("absent");
    await screen.findByText("No results");
    expect(container.querySelectorAll("mark[data-find-hit='1']")).toHaveLength(0);
    fireEvent.click(screen.getByRole("button", { name: "Remove termination" }));
    type("");
    await waitFor(() => expect(container.querySelector("mark.search-hit")?.textContent).toBe("Pay"));
  });

  it("wraps every hit in <mark>, counts them, and steps with Enter / Shift+Enter", async () => {
    window.scrollTo = vi.fn();
    const { container } = render(<Harness />);
    const input = screen.getByRole("searchbox", { name: "Find in agreement" });

    fireEvent.change(input, { target: { value: "indemnified party" } });

    await waitFor(() => expect(screen.getByText("1 of 3")).toBeTruthy());
    const marks = container.querySelectorAll("mark[data-find-hit]");
    // Heading of 1.1, its body, and the lower-case hit in 1.3.
    expect(Array.from(marks).map((mark) => mark.textContent)).toEqual([
      "Indemnified Party",
      "Indemnified Party",
      "indemnified party",
    ]);
    expect(container.querySelectorAll("mark[data-find-current]")).toHaveLength(1);
    expect(marks[0].hasAttribute("data-find-current")).toBe(true);

    fireEvent.keyDown(input, { key: "Enter" });
    await waitFor(() => expect(screen.getByText("2 of 3")).toBeTruthy());
    expect(marks[1].hasAttribute("data-find-current")).toBe(true);
    expect(marks[0].hasAttribute("data-find-current")).toBe(false);

    fireEvent.keyDown(input, { key: "Enter" });
    fireEvent.keyDown(input, { key: "Enter" });
    // Wraps around past the last hit.
    await waitFor(() => expect(screen.getByText("1 of 3")).toBeTruthy());

    fireEvent.keyDown(input, { key: "Enter", shiftKey: true });
    await waitFor(() => expect(screen.getByText("3 of 3")).toBeTruthy());
    expect(currentHitText(container)).toBe("indemnified party");
  });

  it("shows no stale result while a new query is applying, then 'No results'", async () => {
    window.scrollTo = vi.fn();
    render(<Harness />);
    const input = screen.getByRole("searchbox", { name: "Find in agreement" });
    fireEvent.change(input, { target: { value: "claims" } });
    await waitFor(() => expect(screen.getByText("1 of 1")).toBeTruthy());

    act(() => {
      fireEvent.change(input, { target: { value: "zzz-not-here" } });
    });
    // Same tick as the keystroke: the old "1 of 1" must not linger.
    expect(screen.queryByText("1 of 1")).toBeNull();
    expect(screen.queryByText("No results")).toBeNull();
    await waitFor(() => expect(screen.getByText("No results")).toBeTruthy());
  });

  it("keeps other terms highlighted and navigates only the selected term", async () => {
    window.scrollTo = vi.fn();
    const { container } = render(<Harness />);
    const input = screen.getByRole("searchbox");
    const marks = () => Array.from(container.querySelectorAll("mark[data-find-hit]"));
    fireEvent.change(input, { target: { value: "party" } });
    await screen.findByText("1 of 3");
    fireEvent.click(screen.getByRole("button", { name: "Add term" }));
    expect(document.activeElement).toBe(input);
    expect(marks()).toHaveLength(3);
    expect(currentHitText(container)).toBeNull();
    fireEvent.change(input, { target: { value: "other" } });
    await screen.findByText("1 of 1");
    expect(currentHitText(container)).toBe("Other");
    expect(marks()).toHaveLength(4);
    expect(new Set(marks().map((mark) => mark.className)).size).toBe(2);
    fireEvent.click(screen.getByRole("button", { name: "party" }));
    await screen.findByText("1 of 3");
    fireEvent.click(screen.getByRole("button", { name: "Previous match" }));
    expect(screen.getByText("3 of 3")).toBeTruthy();
    expect(currentHitText(container)).toBe("party");
    fireEvent.click(screen.getByRole("button", { name: "Remove party" }));
    await screen.findByText("1 of 1");
    expect(currentHitText(container)).toBe("Other");
    expect(marks()).toHaveLength(1);
    expect(screen.queryByRole("group", { name: "Search terms" })).toBeNull();
  });

  it("shows each query once and switches in place, including after a draft is cancelled", async () => {
    const { container } = render(<Harness />);
    const input = screen.getByRole<HTMLInputElement>("searchbox");
    const type = (value: string) => fireEvent.change(input, { target: { value } });
    const add = () => fireEvent.keyDown(input, { key: "Enter", metaKey: true });
    type("party");
    add();
    type("other");
    add();
    type("claims");
    await screen.findByText("1 of 1");
    const terms = screen.getByRole("group", { name: "Search terms" });
    expect(within(terms).queryByRole("button", { name: "claims" })).toBeNull();
    input.blur();
    fireEvent.click(within(terms).getByRole("button", { name: "party" }));
    expect(document.activeElement).toBe(input);
    expect(input.value).toBe("party");
    expect(input.selectionEnd).toBe(5);
    expect(currentHitText(container)).toBe("Party");
    add();
    fireEvent.keyDown(input, { key: "Backspace" });
    expect(input.value).toBe("claims");
    expect(within(terms).getAllByRole("button", { name: /^Remove / })).toHaveLength(3);
  });

  it("gives every term its own row, in order, and stays open while they change", () => {
    const onClose = vi.fn();
    render(<Harness onClose={onClose} />);
    const input = screen.getByRole<HTMLInputElement>("searchbox");
    for (const value of ["party", "other", "claims"]) {
      fireEvent.change(input, { target: { value } });
      fireEvent.click(screen.getByRole("button", { name: "Add term" }));
      expect(document.activeElement).toBe(input);
      expect(input.value).toBe("");
    }
    fireEvent.change(input, { target: { value: "notify" } });
    const rows = within(screen.getByRole("group", { name: "Search terms" }));
    const terms = () => rows.getAllByRole("button", { name: /^Remove / }).map(button => button.title.replace("Remove ", ""));
    expect(terms()).toEqual(["party", "other", "claims", "notify"]);
    fireEvent.click(rows.getByRole("button", { name: "other" }));
    expect(input.value).toBe("other");
    expect(terms()).toEqual(["party", "other", "claims", "notify"]);
    fireEvent.click(rows.getByRole("button", { name: "Remove party" }));
    expect(terms()).toEqual(["other", "claims", "notify"]);
    expect(input.value).toBe("other");
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Close find" }));
    expect(onClose).toHaveBeenCalledOnce();
  });

  it("changes only the selected term's color without moving the current match", async () => {
    window.scrollTo = vi.fn();
    const { container } = render(<Harness />);
    const input = screen.getByRole("searchbox");
    fireEvent.change(input, { target: { value: "other" } });
    fireEvent.keyDown(input, { key: "Enter", metaKey: true });
    fireEvent.change(input, { target: { value: "party" } });
    await screen.findByText("1 of 3");
    fireEvent.keyDown(input, { key: "Enter" });
    const colors = () => Array.from(container.querySelectorAll("mark"), (mark) => mark.className);
    const before = colors();
    fireEvent.keyDown(screen.getByRole("button", { name: "Highlight color, Blue" }), { key: "Enter" });
    fireEvent.click(await screen.findByRole("menuitemradio", { name: "Violet" }));
    await screen.findByRole("button", { name: "Highlight color, Violet" });
    expect(screen.getByText("2 of 3")).toBeTruthy();
    expect(colors()[0]).not.toBe(before[0]);
    expect(colors()[2]).toBe(before[2]);
    expect(container.querySelectorAll("[data-find-current]")).toHaveLength(1);
  });

  it("resolves overlapping phrases in favor of the selected term without duplicating text", async () => {
    window.scrollTo = vi.fn();
    const { container } = render(<Harness />);
    const input = screen.getByRole("searchbox");
    const text = () => container.querySelector('[data-section-uuid="s1"] .agreement-children')?.textContent;
    const original = text();
    expect(original).toBeTruthy();
    fireEvent.change(input, { target: { value: "indemnified party" } });
    fireEvent.keyDown(input, { key: "Enter", ctrlKey: true });
    fireEvent.change(input, { target: { value: "party" } });
    await screen.findByText("1 of 3");
    expect(currentHitText(container)).toBe("Party");
    expect(container.querySelectorAll("mark")).toHaveLength(3);
    expect(text()).toBe(original);
    fireEvent.click(screen.getByRole("button", { name: "indemnified party" }));
    await screen.findByText("1 of 3");
    expect(currentHitText(container)).toBe("Indemnified Party");
    expect(container.querySelectorAll("mark")).toHaveLength(3);
    expect(text()).toBe(original);
  });

  it("prevents duplicate or empty drafts from adding extra hits", async () => {
    window.scrollTo = vi.fn();
    const { container } = render(<Harness />);
    const input = screen.getByRole("searchbox");
    const add = screen.getByRole("button", { name: "Add term" }) as HTMLButtonElement;
    expect(add.disabled).toBe(true);
    fireEvent.change(input, { target: { value: "indemnified party" } });
    fireEvent.click(add);
    fireEvent.change(input, { target: { value: " Indemnified   PARTY " } });
    await screen.findByText("Duplicate");
    expect(add.disabled).toBe(true);
    fireEvent.change(input, { target: { value: "indemniﬁed party" } });
    expect(screen.getByText("Duplicate")).toBeTruthy();
    expect(add.disabled).toBe(true);
    expect(container.querySelectorAll("mark")).toHaveLength(3);
    expect(currentHitText(container)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "indemnified party" }));
    await screen.findByText("1 of 3");
    expect(screen.queryByRole("group", { name: "Search terms" })).toBeNull();
  });

  it("clears every term at once and stays ready to type", async () => {
    window.scrollTo = vi.fn();
    const onClose = vi.fn();
    const { container } = render(<Harness onClose={onClose} />);
    const input = screen.getByRole<HTMLInputElement>("searchbox");
    const clear = screen.getByRole<HTMLButtonElement>("button", { name: "Clear all terms" });
    expect(clear.disabled).toBe(true);
    fireEvent.change(input, { target: { value: "claim" } });
    await waitFor(() => expect(container.querySelector("mark[data-find-hit]")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Add term" }));
    expect(clear.disabled).toBe(false);
    fireEvent.click(clear);
    expect(container.querySelector("mark[data-find-hit]")).toBeNull();
    expect(input.value).toBe("");
    expect(document.activeElement).toBe(input);
    expect(screen.queryByRole("group", { name: "Search terms" })).toBeNull();
    expect(onClose).not.toHaveBeenCalled();
  });

  it("closes on Escape and clears highlights when the query is cleared", async () => {
    window.scrollTo = vi.fn();
    const onClose = vi.fn();
    const { container } = render(<Harness onClose={onClose} />);
    const input = screen.getByRole("searchbox", { name: "Find in agreement" });
    fireEvent.change(input, { target: { value: "other" } });
    await waitFor(() => expect(container.querySelectorAll("mark[data-find-hit]")).toHaveLength(1));

    fireEvent.change(input, { target: { value: "" } });
    await waitFor(() => expect(container.querySelectorAll("mark[data-find-hit]")).toHaveLength(0));

    fireEvent.keyDown(input, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});

describe("ReaderBackLink", () => {
  const renderLink = (from: string | null, compact = false) =>
    render(
      <MemoryRouter>
        <ReaderBackLink origin={parseAgreementOrigin(from)} compact={compact} />
      </MemoryRouter>,
    );

  it.each([
    ["/search?standard_id=x", "Back to Search"],
    ["/favorites", "Back to Favorites"],
    ["/account/excerpts", "Back to Saved excerpts"],
    ["/agreement-index", "Back to Index"],
    ["/compare/tax", "Back to comparison"],
  ])("labels the back link for %s", (from, label) => {
    renderLink(from);
    const link = screen.getByRole("link", { name: label });
    expect(link.getAttribute("href")).toBe(from);
  });

  it("keeps the label as the accessible name when compact", () => {
    renderLink("/favorites", true);
    expect(screen.getByRole("link", { name: "Back to Favorites" })).toBeTruthy();
  });

  it("falls back to a Search breadcrumb without an origin", () => {
    renderLink(null);
    expect(screen.getByRole("navigation", { name: "Breadcrumb" })).toBeTruthy();
    const link = screen.getByRole("link", { name: "Search" });
    expect(link.getAttribute("href")).toBe("/search");
    expect(screen.queryByText(/Back to/)).toBeNull();
  });
});
