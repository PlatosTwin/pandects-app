// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { CheckboxFilter } from "./CheckboxFilter";
import { TextFilter } from "./TextFilter";

const FIRMS = [
  "Cooley LLP", "Latham & Watkins LLP", "Wachtell, Lipton, Rosen & Katz", "White & Case LLP", "Wilson Sonsini Goodrich & Rosati",
];

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView");
});

const announced = () => {
  const id = screen.getByRole("combobox").getAttribute("aria-activedescendant");
  return id && document.getElementById(id)?.textContent;
};

async function openFilter(props: Partial<Parameters<typeof CheckboxFilter>[0]> = {}) {
  const onToggle = vi.fn();
  render(<CheckboxFilter label="Target counsel" options={FIRMS} selectedValues={[]} onToggle={onToggle} {...props} />);
  fireEvent.click(screen.getByRole("button", { name: "Target counsel" }));
  return { input: await screen.findByRole("combobox"), onToggle };
}

it("announces the option that Enter selects, from the first letter on", async () => {
  const { input, onToggle } = await openFilter();
  await waitFor(() => expect(announced()).toBe("Cooley LLP"));
  for (const [query, firm] of [["w", FIRMS[2]], ["wa", FIRMS[2]], ["wat", FIRMS[1]], ["watk", FIRMS[1]]]) {
    fireEvent.change(input, { target: { value: query } });
    await waitFor(() => expect(announced()).toBe(firm));
  }
  fireEvent.keyDown(input, { key: "Enter" });
  expect(onToggle).toHaveBeenCalledExactlyOnceWith(FIRMS[1]);
  fireEvent.change(input, { target: { value: "zzz" } });
  await waitFor(() => expect(announced()).toBeNull());
});

it("returns to the top of the list for each new text, and not for an arrow key", async () => {
  const { input } = await openFilter();
  const list = screen.getByRole("listbox");
  const frames = () => act(() => new Promise<void>((done) => requestAnimationFrame(() => requestAnimationFrame(() => done()))));
  for (const query of ["l", "la", "lat"]) {
    list.scrollTop = 521;
    fireEvent.change(input, { target: { value: query } });
    await frames();
    expect([query, list.scrollTop]).toEqual([query, 0]);
  }
  list.scrollTop = 521;
  fireEvent.keyDown(input, { key: "ArrowDown" });
  await frames();
  expect(list.scrollTop).toBe(521);
});

it("finds a firm by the usual forms of its name", async () => {
  const firms = ["Latham & Watkins", "O’Melveny & Myers", "Paul, Weiss, Rifkind, Wharton & Garrison", "Gómez-Acebo & Pombo"];
  const { input } = await openFilter({ options: firms });
  for (const [query, firm] of [
    ["Latham and Watkins", firms[0]], ["Latham & Watkins LLP", firms[0]], ["O'Melveny", firms[1]],
    ["Paul Weiss", firms[2]], ["Paul Weiss L.L.P.", firms[2]], ["gomez acebo", firms[3]],
  ]) {
    fireEvent.change(input, { target: { value: query } });
    await waitFor(() => expect(screen.getAllByRole("option").map((option) => option.textContent)).toEqual([firm]));
  }
});

it.each([
  ["DLA Piper LLP (US)", "DLA Piper"],
  ["Squire Patton Boggs (US) LLP", "Squire Patton Boggs"],
  ["Wilson Sonsini Goodrich & Rosati, Professional Corporation", "Wilson Sonsini Goodrich & Rosati"],
  ["Buchalter, A Professional Corporation", "Buchalter"],
  ["Moore and Van Allen PLLC", "Moore & Van Allen"],
  ["Carlton Fields, P.A.", "Carlton Fields, P.A."],
])("finds %s", async (query, firm) => {
  const { input } = await openFilter({
    options: ["Buchalter", "Carlton Fields, P.A.", "DLA Piper", "Moore & Van Allen", "Squire Patton Boggs", "Wilson Sonsini Goodrich & Rosati"],
  });
  fireEvent.change(input, { target: { value: query } });
  await waitFor(() => expect(screen.getAllByRole("option").map((option) => option.textContent)).toEqual([firm]));
});

it("does not match the letters of an “and” that the list prints as “&”", async () => {
  const firms = [
    "Advokatfirman Hammarskiöld & Co", "Ropes & Gray", "Shea Nerland Calnan",
    "Shumaker, Loop & Kendrick", "Skadden, Arps, Slate, Meagher & Flom", "Sullivan & Cromwell",
    "Wagner Kirkman Blaine Klomparens & Youmans",
  ];
  const { input } = await openFilter({ options: firms });
  const shown = () => screen.getAllByRole("option").map((option) => option.textContent);
  fireEvent.change(input, { target: { value: "S&C" } });
  await waitFor(() => expect(shown()[0]).toBe("Sullivan & Cromwell"));
  expect(shown()).not.toContain("Shea Nerland Calnan");
  for (const [query, firm] of [["Skadden", firms[4]], ["Ropes and Gray", firms[1]]]) {
    fireEvent.change(input, { target: { value: query } });
    await waitFor(() => expect(shown()).toEqual([firm]));
  }
});

it("announces the first name that loads from the server", async () => {
  const { input } = await openFilter({ options: [], asyncSearch: { loadOptions: async (query) => [`${query} Corp`, "Other"] } });
  fireEvent.change(input, { target: { value: "Acme" } });
  await waitFor(() => expect(announced()).toBe("Acme Corp"));
});

it("uses the phone text size of the shared input in the ID filters, so iOS does not zoom in", () => {
  render(<TextFilter label="Agreement ID" value="" onCommit={vi.fn()} />);
  const { classList } = screen.getByRole("textbox", { name: "Agreement ID" });
  expect([classList.contains("text-base"), classList.contains("text-sm")]).toEqual([true, false]);
});
