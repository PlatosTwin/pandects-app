// @vitest-environment jsdom
import fs from "node:fs";
import path from "node:path";
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";

import { SegmentedControl } from "./segmented-control";
import { Tabs, TabsList, TabsTrigger } from "./tabs";

afterEach(cleanup);

/** The selector of the forced-colors rule in global.css that holds this declaration. */
function selectorOf(declaration: string) {
  const css = fs.readFileSync(path.resolve(process.cwd(), "client/global.css"), "utf8");
  const block = css.match(/@media \(forced-colors: active\) \{(.*?)\n\}/s)?.[1] ?? "";
  const rule = [...block.matchAll(/([^{}]+)\{([^{}]+)\}/g)].find(([, , body]) => body.includes(declaration));
  if (!rule) throw new Error(`No forced-colors rule has ${declaration}`);
  return rule[1].trim();
}

const matching = (selector: string) => screen.getAllByText(/./).filter((node) => node.matches(selector)).map((node) => node.textContent);

it("frames the selected choice of each switch in forced colors, and no other", () => {
  render(
    <>
      <SegmentedControl aria-label="Mode" value="b" onValueChange={() => {}} options={[{ value: "a", label: "Sections" }, { value: "b", label: "Deals" }]} />
      <Tabs value="d">
        <TabsList>
          <TabsTrigger value="c">All</TabsTrigger>
          <TabsTrigger value="d">Excerpts</TabsTrigger>
        </TabsList>
      </Tabs>
      <button aria-pressed="true">Tree entry</button>
      <button aria-pressed="false">Other entry</button>
    </>,
  );
  expect(matching(selectorOf("Highlight"))).toEqual(["Deals", "Excerpts", "Tree entry"]);
});

it("hides the transparent line of links and tabs in forced colors, and keeps a badge's edge", () => {
  render(
    <>
      <a href="/a" className="border-l-2 border-transparent">Other page</a>
      <a href="/b" className="border-l-2 border-vermilion">This page</a>
      <div className="border border-transparent">Badge</div>
    </>,
  );
  expect(matching(selectorOf("Canvas"))).toEqual(["Other page"]);
});

it("wraps a switch that is wider than the page, so that large text never cuts the selected choice", () => {
  render(
    <>
      <SegmentedControl aria-label="Mode" value="a" onValueChange={() => {}} options={[{ value: "a", label: "Tax" }]} />
      <Tabs value="b">
        <TabsList>
          <TabsTrigger value="b">Excerpts</TabsTrigger>
        </TabsList>
      </Tabs>
    </>,
  );
  for (const group of [screen.getByRole("radiogroup"), screen.getByRole("tablist")]) {
    expect(group.classList.contains("flex-wrap")).toBe(true);
  }
});
