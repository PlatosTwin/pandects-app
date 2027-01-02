// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it } from "vitest";
import XmlSchema from "./XmlSchema";

afterEach(cleanup);

// The structure that etl/src/etl/domain/f_xml.py writes for a body.
it("shows the page attribute and the text outside sections", () => {
  render(<MemoryRouter><XmlSchema /></MemoryRouter>);
  const tree = screen.getByRole("region", { name: "XML element tree" }).textContent ?? "";
  const xml = new DOMParser().parseFromString(tree, "application/xml");
  expect(xml.querySelector("parsererror")).toBeNull();
  expect(screen.getByRole("button", { name: "Copy XML element tree" })).toBeTruthy();
  for (const name of ["article", "section"]) {
    expect(xml.querySelector(name)?.getAttributeNames(), name)
      .toEqual(["title", "uuid", "order", "standardId", "pageUUID"]);
  }
  for (const parent of ["body", "article", "section", "definition"]) {
    expect(xml.querySelector(`${parent} > text`), parent).not.toBeNull();
  }
});
